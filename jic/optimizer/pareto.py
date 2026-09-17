"""
Pareto multi-objective optimization using random search.
"""
from typing import List
import numpy as np
from .base import BaseOptimizer, OptimizationResult
from .objectives import Objective
from .search_space import SearchSpace


class ParetoOptimizer(BaseOptimizer):
    """
    Multi-objective optimizer that finds Pareto-optimal architectures.
    
    Uses random sampling to explore the search space and identifies
    architectures where no other architecture dominates in all objectives.
    """
    
    def __init__(
        self,
        search_space: SearchSpace,
        objectives: List[Objective],
        input_size: int,
        output_size: int,
        n_trials: int = 50,
        verbose: bool = True
    ):
        super().__init__(search_space, objectives, input_size, output_size, n_trials, verbose)
    
    def optimize(self) -> OptimizationResult:
        """
        Run Pareto optimization.
        
        Returns:
            OptimizationResult with Pareto front
        """
        self._log(f"\n{'='*60}")
        self._log(f"Starting Pareto Optimization ({self.n_trials} trials)")
        self._log(f"{'='*60}\n")
        
        for trial in range(self.n_trials):
            self._log(f"Trial {trial + 1}/{self.n_trials}")
            
            # Sample random architecture
            config = self.search_space.sample_random()
            
            self._log(f"  Config: {config['num_layers']} layers, "
                     f"neurons={config['neurons']}, "
                     f"activation={config['activation']}")
            
            # Evaluate
            arch = self.evaluate_architecture(config)
            
            self._log(f"  → FLOPs: {arch.flops:,}, Params: {arch.params:,}, "
                     f"Accuracy: {arch.accuracy:.4f}\n")
        
        # Compute and return results
        result = OptimizationResult(self.evaluated_architectures)
        pareto_front = result.compute_pareto_front()
        
        self._log(f"\n{'='*60}")
        self._log(f"Optimization Complete!")
        self._log(f"Total architectures evaluated: {len(self.evaluated_architectures)}")
        self._log(f"Pareto front size: {len(pareto_front)}")
        self._log(f"{'='*60}\n")
        
        return result