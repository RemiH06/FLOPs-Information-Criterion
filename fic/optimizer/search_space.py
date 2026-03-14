"""
Search space definition for neural architecture search.
"""
from typing import List, Tuple, Union, Any
import numpy as np


class SearchSpace:
    """
    Defines the search space for neural architecture optimization.
    
    Attributes:
        num_layers: Tuple (min, max) for number of layers
        neurons_per_layer: Tuple (min, max) for neurons per layer
        activation: List of activation function names
        dropout: Tuple (min, max) for dropout rate
        batch_norm: List [True, False] for batch normalization
    """
    
    def __init__(
        self,
        num_layers: Tuple[int, int] = (2, 10),
        neurons_per_layer: Tuple[int, int] = (32, 512),
        activation: List[str] = None,
        dropout: Tuple[float, float] = (0.0, 0.5),
        batch_norm: List[bool] = None
    ):
        self.num_layers = num_layers
        self.neurons_per_layer = neurons_per_layer
        self.activation = activation or ['relu', 'tanh', 'sigmoid', 'gelu', 'leaky_relu', 'elu']
        self.dropout = dropout
        self.batch_norm = batch_norm or [True, False]
        
        self._validate()
    
    def _validate(self):
        """Validate search space parameters."""
        assert self.num_layers[0] > 0, "Minimum layers must be > 0"
        assert self.num_layers[1] >= self.num_layers[0], "Max layers must be >= min layers"
        assert self.neurons_per_layer[0] > 0, "Minimum neurons must be > 0"
        assert self.neurons_per_layer[1] >= self.neurons_per_layer[0], "Max neurons must be >= min"
        assert 0.0 <= self.dropout[0] <= 1.0, "Dropout must be in [0, 1]"
        assert 0.0 <= self.dropout[1] <= 1.0, "Dropout must be in [0, 1]"
        assert len(self.activation) > 0, "Must have at least one activation function"
    
    def sample_random(self) -> dict:
        """Sample a random architecture from the search space."""
        num_layers = np.random.randint(self.num_layers[0], self.num_layers[1] + 1)
        
        # Sample neurons for each layer (can vary per layer)
        neurons = [
            np.random.randint(self.neurons_per_layer[0], self.neurons_per_layer[1] + 1)
            for _ in range(num_layers)
        ]
        
        activation = np.random.choice(self.activation)
        dropout = np.random.uniform(self.dropout[0], self.dropout[1])
        batch_norm = np.random.choice(self.batch_norm)
        
        return {
            'num_layers': num_layers,
            'neurons': neurons,
            'activation': activation,
            'dropout': dropout,
            'batch_norm': batch_norm
        }
    
    def sample_continuous(self) -> dict:
        """
        Sample with continuous values (for gradient-based optimization).
        Used in relaxation - will need rounding later.
        """
        num_layers_cont = np.random.uniform(self.num_layers[0], self.num_layers[1] + 1)
        
        neurons_cont = [
            np.random.uniform(self.neurons_per_layer[0], self.neurons_per_layer[1] + 1)
            for _ in range(int(np.round(num_layers_cont)))
        ]
        
        # Activation as one-hot vector for differentiability
        activation_idx = np.random.randint(0, len(self.activation))
        
        dropout_cont = np.random.uniform(self.dropout[0], self.dropout[1])
        batch_norm_cont = np.random.uniform(0, 1)  # Will threshold at 0.5
        
        return {
            'num_layers': num_layers_cont,
            'neurons': neurons_cont,
            'activation_idx': activation_idx,
            'dropout': dropout_cont,
            'batch_norm': batch_norm_cont
        }
    
    def discretize(self, continuous_config: dict) -> dict:
        """Convert continuous config to discrete architecture."""
        num_layers = int(np.round(continuous_config['num_layers']))
        num_layers = np.clip(num_layers, self.num_layers[0], self.num_layers[1])
        
        neurons = [
            int(np.round(n)) for n in continuous_config['neurons'][:num_layers]
        ]
        neurons = [
            np.clip(n, self.neurons_per_layer[0], self.neurons_per_layer[1])
            for n in neurons
        ]
        
        activation_idx = int(continuous_config.get('activation_idx', 0))
        activation_idx = np.clip(activation_idx, 0, len(self.activation) - 1)
        activation = self.activation[activation_idx]
        
        dropout = np.clip(continuous_config['dropout'], self.dropout[0], self.dropout[1])
        batch_norm = continuous_config['batch_norm'] > 0.5
        
        return {
            'num_layers': num_layers,
            'neurons': neurons,
            'activation': activation,
            'dropout': dropout,
            'batch_norm': batch_norm
        }
    
    def get_bounds(self) -> dict:
        """Get parameter bounds for optimization algorithms."""
        return {
            'num_layers': self.num_layers,
            'neurons_per_layer': self.neurons_per_layer,
            'dropout': self.dropout,
            'n_activations': len(self.activation)
        }