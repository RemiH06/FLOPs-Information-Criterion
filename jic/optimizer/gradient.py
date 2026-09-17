"""
Gradient-based optimization with continuous relaxation.
Uses gradient descent on continuous proxy of discrete architecture parameters.
"""
from typing import List
import numpy as np
from .base import BaseOptimizer, OptimizationResult
from .objectives import Objective
from .search_space import SearchSpace


class GradientOptimizer(BaseOptimizer):
    """
    Gradient-based optimizer using continuous relaxation.
    
    Treats discrete parameters as continuous during optimization,
    then discretizes to valid architectures.
    
    Uses finite differences to approximate gradients since
    the objective function is not analytically differentiable.
    """
    
    def __init__(
        self,
        search_space: SearchSpace,
        objectives: List[Objective],
        input_size: int,
        output_size: int,
        n_trials: int = 50,
        verbose: bool = True,
        learning_rate: float = 0.1,
        n_restarts: int = 5
    ):
        super().__init__(search_space, objectives, input_size, output_size, n_trials, verbose)
        self.learning_rate = learning_rate
        self.n_restarts = n_restarts
        self.epsilon = 0.01  # For finite differences
    
    def optimize(self) -> OptimizationResult:
        """
        Run gradient-based optimization with multiple random restarts.
        
        Returns:
            OptimizationResult with best architectures found
        """
        self._log(f"\n{'='*60}")
        self._log(f"Starting Gradient-Based Optimization")
        self._log(f"Restarts: {self.n_restarts}, Steps per restart: {self.n_trials // self.n_restarts}")
        self._log(f"{'='*60}\n")
        
        trials_per_restart = max(1, self.n_trials // self.n_restarts)
        
        for restart in range(self.n_restarts):
            self._log(f"\n--- Restart {restart + 1}/{self.n_restarts} ---")
            
            # Random initialization
            continuous_params = self._initialize_continuous()
            
            # Gradient descent
            for step in range(trials_per_restart):
                self._log(f"\nStep {step + 1}/{trials_per_restart}")
                
                # Evaluate current point
                discrete_config = self.search_space.discretize(continuous_params)
                arch = self.evaluate_architecture(discrete_config)
                
                current_score = self._combined_objective(arch)
                
                self._log(f"  Current: {arch.config['num_layers']} layers, "
                         f"neurons={arch.config['neurons'][:3]}..., "
                         f"score={current_score:.4f}")
                
                # Compute gradient via finite differences
                gradient = self._compute_gradient(continuous_params, current_score)
                
                # Gradient descent step
                continuous_params = self._update_params(continuous_params, gradient)
        
        # Create optimization result
        opt_result = OptimizationResult(self.evaluated_architectures)
        
        self._log(f"\n{'='*60}")
        self._log(f"Optimization Complete!")
        self._log(f"Total architectures evaluated: {len(self.evaluated_architectures)}")
        self._log(f"{'='*60}\n")
        
        return opt_result
    
    def _initialize_continuous(self) -> dict:
        """Initialize continuous parameters randomly."""
        return self.search_space.sample_continuous()
    
    def _combined_objective(self, arch) -> float:
        """Compute combined objective score."""
        score = 0.0
        for obj in self.objectives:
            obj_score = obj.evaluate(arch)
            if not obj.minimize:
                obj_score = -obj_score
            score += obj.weight * obj_score
        return score
    
    def _compute_gradient(self, params: dict, current_score: float) -> dict:
        """
        Compute gradient via finite differences.
        ∇f ≈ (f(x + ε) - f(x)) / ε
        """
        gradient = {}
        
        # Gradient w.r.t. num_layers
        params_plus = params.copy()
        params_plus['num_layers'] = params['num_layers'] + self.epsilon
        config_plus = self.search_space.discretize(params_plus)
        
        # Quick evaluation without storing
        arch_plus = self.evaluate_architecture(config_plus)
        score_plus = self._combined_objective(arch_plus)
        
        gradient['num_layers'] = (score_plus - current_score) / self.epsilon
        
        # Gradient w.r.t. neurons (average across layers)
        if len(params['neurons']) > 0:
            neurons_grad = []
            for i in range(len(params['neurons'])):
                params_plus = params.copy()
                params_plus['neurons'] = params['neurons'].copy()
                params_plus['neurons'][i] += self.epsilon
                
                config_plus = self.search_space.discretize(params_plus)
                arch_plus = self.evaluate_architecture(config_plus)
                score_plus = self._combined_objective(arch_plus)
                
                neurons_grad.append((score_plus - current_score) / self.epsilon)
            
            gradient['neurons'] = neurons_grad
        
        # Gradient w.r.t. dropout
        params_plus = params.copy()
        params_plus['dropout'] = np.clip(params['dropout'] + self.epsilon, 0, 1)
        config_plus = self.search_space.discretize(params_plus)
        arch_plus = self.evaluate_architecture(config_plus)
        score_plus = self._combined_objective(arch_plus)
        
        gradient['dropout'] = (score_plus - current_score) / self.epsilon
        
        return gradient
    
    def _update_params(self, params: dict, gradient: dict) -> dict:
        """Update continuous parameters using gradient descent."""
        new_params = params.copy()
        
        # Update with clipping to bounds
        new_params['num_layers'] = np.clip(
            params['num_layers'] - self.learning_rate * gradient['num_layers'],
            self.search_space.num_layers[0],
            self.search_space.num_layers[1]
        )
        
        if 'neurons' in gradient and len(params['neurons']) > 0:
            new_params['neurons'] = [
                np.clip(
                    n - self.learning_rate * g,
                    self.search_space.neurons_per_layer[0],
                    self.search_space.neurons_per_layer[1]
                )
                for n, g in zip(params['neurons'], gradient['neurons'])
            ]
        
        new_params['dropout'] = np.clip(
            params['dropout'] - self.learning_rate * gradient['dropout'],
            self.search_space.dropout[0],
            self.search_space.dropout[1]
        )
        
        return new_params