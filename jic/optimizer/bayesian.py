"""
Bayesian optimization for neural architecture search.
Uses Gaussian Process to model objective function and intelligently sample.
"""
from typing import List
import numpy as np
from .base import BaseOptimizer, OptimizationResult
from .objectives import Objective
from .search_space import SearchSpace

try:
    from skopt import gp_minimize
    from skopt.space import Integer, Real, Categorical
    SKOPT_AVAILABLE = True
except ImportError:
    SKOPT_AVAILABLE = False


class BayesianOptimizer(BaseOptimizer):
    """
    Bayesian optimizer using Gaussian Processes.
    
    Intelligently explores search space by modeling the objective function
    and selecting points that maximize expected improvement.
    
    Requires: scikit-optimize
    Install: pip install scikit-optimize
    """
    
    def __init__(
        self,
        search_space: SearchSpace,
        objectives: List[Objective],
        input_size: int,
        output_size: int,
        n_trials: int = 50,
        verbose: bool = True,
        n_initial_points: int = 10
    ):
        super().__init__(search_space, objectives, input_size, output_size, n_trials, verbose)
        self.n_initial_points = n_initial_points
        
        if not SKOPT_AVAILABLE:
            raise ImportError(
                "Bayesian optimization requires scikit-optimize.\n"
                "Install: pip install scikit-optimize"
            )
    
    def optimize(self) -> OptimizationResult:
        """
        Run Bayesian optimization.
        
        Returns:
            OptimizationResult with best architectures found
        """
        self._log(f"\n{'='*60}")
        self._log(f"Starting Bayesian Optimization ({self.n_trials} trials)")
        self._log(f"{'='*60}\n")
        
        # Define search space for skopt
        dimensions = [
            Integer(self.search_space.num_layers[0], self.search_space.num_layers[1], 
                   name='num_layers'),
            Integer(self.search_space.neurons_per_layer[0], 
                   self.search_space.neurons_per_layer[1], 
                   name='neurons_base'),
            Categorical(self.search_space.activation, name='activation'),
            Real(self.search_space.dropout[0], self.search_space.dropout[1], 
                 name='dropout'),
            Categorical(self.search_space.batch_norm, name='batch_norm')
        ]
        
        trial_counter = [0]
        
        def objective_function(params):
            """Objective to minimize (combined objectives)."""
            trial_counter[0] += 1
            self._log(f"Trial {trial_counter[0]}/{self.n_trials}")
            
            # Unpack parameters
            num_layers = params[0]
            neurons_base = params[1]
            activation = params[2]
            dropout = params[3]
            batch_norm = params[4]
            
            # Create neuron configuration
            neurons = [neurons_base] * num_layers
            
            config = {
                'num_layers': num_layers,
                'neurons': neurons,
                'activation': activation,
                'dropout': dropout,
                'batch_norm': batch_norm
            }
            
            self._log(f"  Config: {num_layers} layers, "
                     f"neurons={neurons}, "
                     f"activation={activation}")
            
            # Evaluate architecture
            arch = self.evaluate_architecture(config)
            
            # Combine objectives (weighted sum for single-objective BO)
            # Bayesian optimization is single-objective, so we need to combine
            combined_score = 0.0
            for obj in self.objectives:
                score = obj.evaluate(arch)
                if not obj.minimize:
                    score = -score  # Convert maximization to minimization
                combined_score += obj.weight * score
            
            self._log(f"  → FLOPs: {arch.flops:,}, Params: {arch.params:,}, "
                     f"Accuracy: {arch.accuracy:.4f}")
            self._log(f"  Combined score: {combined_score:.4f}\n")
            
            return combined_score
        
        # Run Bayesian optimization
        result = gp_minimize(
            objective_function,
            dimensions,
            n_calls=self.n_trials,
            n_initial_points=self.n_initial_points,
            random_state=42,
            verbose=False
        )
        
        # Create optimization result
        opt_result = OptimizationResult(self.evaluated_architectures)
        
        self._log(f"\n{'='*60}")
        self._log(f"Optimization Complete!")
        self._log(f"Total architectures evaluated: {len(self.evaluated_architectures)}")
        self._log(f"Best combined score: {result.fun:.4f}")
        self._log(f"{'='*60}\n")
        
        return opt_result