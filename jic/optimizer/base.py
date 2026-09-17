"""
Base optimizer class for neural architecture search.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np
from .search_space import SearchSpace
from .objectives import Objective
from .architecture import Architecture


class OptimizationResult:
    """Container for optimization results."""
    
    def __init__(self, architectures: List[Architecture]):
        self.architectures = architectures
        self.pareto_front = None
    
    def compute_pareto_front(self):
        """
        Compute Pareto front from architectures.
        An architecture is Pareto optimal if no other architecture
        dominates it in all objectives.
        """
        pareto = []
        
        for i, arch_i in enumerate(self.architectures):
            is_dominated = False
            
            for j, arch_j in enumerate(self.architectures):
                if i == j:
                    continue
                
                # Check if arch_j dominates arch_i
                # (better in all objectives)
                if arch_j.flops <= arch_i.flops and \
                   arch_j.params <= arch_i.params and \
                   arch_j.accuracy >= arch_i.accuracy:
                    
                    # Strict domination (better in at least one)
                    if arch_j.flops < arch_i.flops or \
                       arch_j.params < arch_i.params or \
                       arch_j.accuracy > arch_i.accuracy:
                        is_dominated = True
                        break
            
            if not is_dominated:
                pareto.append(arch_i)
        
        self.pareto_front = sorted(pareto, key=lambda a: a.flops)
        return self.pareto_front
    
    def get_pareto_front(self, top_k: int = None) -> List[Architecture]:
        """Get Pareto optimal architectures."""
        if self.pareto_front is None:
            self.compute_pareto_front()
        
        if top_k is None:
            return self.pareto_front
        return self.pareto_front[:top_k]
    
    def get_best(self, metric: str = 'accuracy') -> Architecture:
        """Get single best architecture by metric."""
        if metric == 'accuracy':
            return max(self.architectures, key=lambda a: a.accuracy)
        elif metric == 'flops':
            return min(self.architectures, key=lambda a: a.flops)
        elif metric == 'params':
            return min(self.architectures, key=lambda a: a.params)
        else:
            raise ValueError(f"Unknown metric: {metric}")


class BaseOptimizer(ABC):
    """
    Abstract base class for architecture optimizers.
    
    All optimizers must implement the optimize() method.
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
        self.search_space = search_space
        self.objectives = objectives
        self.input_size = input_size
        self.output_size = output_size
        self.n_trials = n_trials
        self.verbose = verbose
        
        self.evaluated_architectures = []
    
    @abstractmethod
    def optimize(self) -> OptimizationResult:
        """Run optimization and return results."""
        pass
    
    def evaluate_architecture(self, config: Dict[str, Any]) -> Architecture:
        """
        Build and evaluate a single architecture.
        
        Args:
            config: Architecture configuration dictionary
            
        Returns:
            Architecture object with computed metrics
        """
        arch = Architecture(config)
        
        # Build model
        arch.build_model(self.input_size, self.output_size)
        
        # Compute FLOPs
        arch.compute_flops(self.input_size, self.output_size)
        
        # Store n_samples for information criteria
        for obj in self.objectives:
            if hasattr(obj, 'n_samples_val'):
                arch.n_samples = obj.n_samples_val
                break
        
        # Evaluate all objectives
        for obj in self.objectives:
            score = obj.evaluate(arch)
            if self.verbose:
                obj_name = obj.__class__.__name__
                print(f"  {obj_name}: {score:.4f}")
        
        self.evaluated_architectures.append(arch)
        return arch
    
    def _log(self, message: str):
        """Log message if verbose."""
        if self.verbose:
            print(message)