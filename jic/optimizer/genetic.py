"""
Genetic algorithm for neural architecture search.
Evolves population of architectures through selection, crossover, and mutation.
"""
from typing import List, Tuple
import numpy as np
from .base import BaseOptimizer, OptimizationResult
from .objectives import Objective
from .search_space import SearchSpace


class GeneticOptimizer(BaseOptimizer):
    """
    Genetic algorithm optimizer.
    
    Maintains a population of architectures and evolves them through:
    - Selection: Choose best performers
    - Crossover: Combine two parent architectures
    - Mutation: Random changes to architecture
    """
    
    def __init__(
        self,
        search_space: SearchSpace,
        objectives: List[Objective],
        input_size: int,
        output_size: int,
        n_trials: int = 50,
        verbose: bool = True,
        population_size: int = 10,
        mutation_rate: float = 0.2,
        elite_size: int = 2
    ):
        super().__init__(search_space, objectives, input_size, output_size, n_trials, verbose)
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        self.n_generations = n_trials // population_size
    
    def optimize(self) -> OptimizationResult:
        """
        Run genetic algorithm optimization.
        
        Returns:
            OptimizationResult with best architectures evolved
        """
        self._log(f"\n{'='*60}")
        self._log(f"Starting Genetic Algorithm Optimization")
        self._log(f"Population: {self.population_size}, Generations: {self.n_generations}")
        self._log(f"{'='*60}\n")
        
        # Initialize population
        population = self._initialize_population()
        
        for generation in range(self.n_generations):
            self._log(f"\n{'='*60}")
            self._log(f"Generation {generation + 1}/{self.n_generations}")
            self._log(f"{'='*60}")
            
            # Evaluate population
            fitness_scores = []
            for i, config in enumerate(population):
                self._log(f"\n  Individual {i + 1}/{self.population_size}")
                arch = self.evaluate_architecture(config)
                
                # Compute fitness (lower is better for minimization)
                fitness = self._compute_fitness(arch)
                fitness_scores.append((fitness, config, arch))
                
                self._log(f"    Fitness: {fitness:.4f}, "
                         f"Accuracy: {arch.accuracy:.4f}, "
                         f"FLOPs: {arch.flops:,}")
            
            # Sort by fitness (best first)
            fitness_scores.sort(key=lambda x: x[0])
            
            self._log(f"\n  Best fitness this generation: {fitness_scores[0][0]:.4f}")
            
            # Selection: Keep elites
            new_population = [config for _, config, _ in fitness_scores[:self.elite_size]]
            
            # Crossover and mutation to fill rest of population
            while len(new_population) < self.population_size:
                # Select parents (tournament selection)
                parent1 = self._tournament_select(fitness_scores)
                parent2 = self._tournament_select(fitness_scores)
                
                # Crossover
                child = self._crossover(parent1, parent2)
                
                # Mutation
                if np.random.rand() < self.mutation_rate:
                    child = self._mutate(child)
                
                new_population.append(child)
            
            population = new_population
        
        # Final evaluation of best individuals
        self._log(f"\n{'='*60}")
        self._log("Final Population Evaluation")
        self._log(f"{'='*60}")
        
        for i, config in enumerate(population[:5]):
            self._log(f"\n  Individual {i + 1}")
            arch = self.evaluate_architecture(config)
            self._log(f"    {arch}")
        
        # Create optimization result
        opt_result = OptimizationResult(self.evaluated_architectures)
        
        self._log(f"\n{'='*60}")
        self._log(f"Optimization Complete!")
        self._log(f"Total architectures evaluated: {len(self.evaluated_architectures)}")
        self._log(f"{'='*60}\n")
        
        return opt_result
    
    def _initialize_population(self) -> List[dict]:
        """Create initial random population."""
        return [self.search_space.sample_random() for _ in range(self.population_size)]
    
    def _compute_fitness(self, arch) -> float:
        """Compute fitness score (lower is better)."""
        fitness = 0.0
        for obj in self.objectives:
            score = obj.evaluate(arch)
            if not obj.minimize:
                score = -score
            fitness += obj.weight * score
        return fitness
    
    def _tournament_select(self, fitness_scores: List[Tuple], k: int = 3) -> dict:
        """Select individual via tournament selection."""
        tournament = np.random.choice(len(fitness_scores), k, replace=False)
        best_idx = min(tournament, key=lambda i: fitness_scores[i][0])
        return fitness_scores[best_idx][1]
    
    def _crossover(self, parent1: dict, parent2: dict) -> dict:
        """Combine two parents to create offspring."""
        child = {}
        
        # Number of layers: random choice
        child['num_layers'] = np.random.choice([parent1['num_layers'], parent2['num_layers']])
        
        # Neurons: mix from both parents
        max_layers = max(len(parent1['neurons']), len(parent2['neurons']))
        child['neurons'] = []
        for i in range(child['num_layers']):
            if i < len(parent1['neurons']) and i < len(parent2['neurons']):
                # Average of both parents
                child['neurons'].append(
                    int((parent1['neurons'][i] + parent2['neurons'][i]) / 2)
                )
            elif i < len(parent1['neurons']):
                child['neurons'].append(parent1['neurons'][i])
            else:
                child['neurons'].append(parent2['neurons'][i])
        
        # Activation: random choice
        child['activation'] = np.random.choice([parent1['activation'], parent2['activation']])
        
        # Dropout: average
        child['dropout'] = (parent1['dropout'] + parent2['dropout']) / 2
        
        # Batch norm: random choice
        child['batch_norm'] = np.random.choice([parent1['batch_norm'], parent2['batch_norm']])
        
        return child
    
    def _mutate(self, config: dict) -> dict:
        """Apply random mutation to configuration."""
        mutated = config.copy()
        
        mutation_type = np.random.choice(['layers', 'neurons', 'activation', 'dropout', 'batch_norm'])
        
        if mutation_type == 'layers':
            # Add or remove a layer
            if np.random.rand() < 0.5 and mutated['num_layers'] > self.search_space.num_layers[0]:
                mutated['num_layers'] -= 1
                mutated['neurons'] = mutated['neurons'][:-1]
            elif mutated['num_layers'] < self.search_space.num_layers[1]:
                mutated['num_layers'] += 1
                new_neurons = np.random.randint(
                    self.search_space.neurons_per_layer[0],
                    self.search_space.neurons_per_layer[1]
                )
                mutated['neurons'].append(new_neurons)
        
        elif mutation_type == 'neurons':
            # Mutate number of neurons in random layer
            if len(mutated['neurons']) > 0:
                layer_idx = np.random.randint(len(mutated['neurons']))
                delta = np.random.randint(-32, 33)
                mutated['neurons'][layer_idx] = np.clip(
                    mutated['neurons'][layer_idx] + delta,
                    self.search_space.neurons_per_layer[0],
                    self.search_space.neurons_per_layer[1]
                )
        
        elif mutation_type == 'activation':
            mutated['activation'] = np.random.choice(self.search_space.activation)
        
        elif mutation_type == 'dropout':
            mutated['dropout'] = np.clip(
                mutated['dropout'] + np.random.uniform(-0.1, 0.1),
                self.search_space.dropout[0],
                self.search_space.dropout[1]
            )
        
        elif mutation_type == 'batch_norm':
            mutated['batch_norm'] = not mutated['batch_norm']
        
        return mutated