"""
Neural network architecture representation and building.
"""
import torch
import torch.nn as nn
from typing import List, Dict, Any


class Architecture:
    """
    Represents a neural network architecture configuration.

    Attributes:
        config: Dictionary with architecture parameters
        flops: Estimated FLOPs (computed after building)
        params: Number of trainable parameters
        accuracy: Validation accuracy (computed after training)
        log_likelihood: Log-likelihood on validation set
        n_samples: Tamano de la muestra de validacion usada para log_likelihood
        energy_joules: Energia real medida (Joules). Sin default: JICObjective
            falla si no esta asignada, en vez de adivinarla.
        aic: Akaike Information Criterion
        bic: Bayesian Information Criterion
        jic: Joule Information Criterion (antes FIC)
        jic_components: Breakdown del calculo de JIC
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.flops = None
        self.params = None
        self.accuracy = None
        self.log_likelihood = None
        self.n_samples = None
        self.energy_joules = None

        # Information criteria
        self.aic = None
        self.bic = None
        self.jic = None
        self.jic_components = None

        self.model = None

    def build_model(self, input_size: int, output_size: int) -> nn.Module:
        """
        Build PyTorch model from architecture config.

        Args:
            input_size: Input feature dimension
            output_size: Number of output classes (or 1 for regression)

        Returns:
            PyTorch nn.Module
        """
        layers = []
        prev_size = input_size

        for i, neurons in enumerate(self.config['neurons']):
            # Linear layer
            layers.append(nn.Linear(prev_size, neurons))

            # Batch norm (optional)
            if self.config['batch_norm']:
                layers.append(nn.BatchNorm1d(neurons))

            # Activation
            layers.append(self._get_activation(self.config['activation']))

            # Dropout
            if self.config['dropout'] > 0:
                layers.append(nn.Dropout(self.config['dropout']))

            prev_size = neurons

        # Output layer (no activation for regression, softmax handled in loss for classification)
        layers.append(nn.Linear(prev_size, output_size))

        self.model = nn.Sequential(*layers)
        self.params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        return self.model

    def _get_activation(self, name: str) -> nn.Module:
        """Get activation function by name."""
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'gelu': nn.GELU(),
            'leaky_relu': nn.LeakyReLU(0.2),
            'elu': nn.ELU()
        }
        return activations.get(name.lower(), nn.ReLU())

    def compute_flops(self, input_size: int, output_size: int) -> int:
        """
        Estimate FLOPs for forward pass.
        Simple estimation: 2 * MAC operations per layer.
        """
        if self.model is None:
            self.build_model(input_size, output_size)

        flops = 0
        prev_size = input_size

        for neurons in self.config['neurons']:
            # Linear: 2 * in_features * out_features (MAC operations)
            flops += 2 * prev_size * neurons

            # Batch norm: ~4 ops per neuron
            if self.config['batch_norm']:
                flops += 4 * neurons

            # Activation: ~1 op per neuron
            flops += neurons

            prev_size = neurons

        # Output layer
        flops += 2 * prev_size * output_size

        self.flops = flops
        return flops

    def __repr__(self) -> str:
        """String representation."""
        acc_str = f"{self.accuracy:.4f}" if self.accuracy is not None else "N/A"
        jic_str = f", JIC={self.jic:.2f}" if self.jic is not None else ""
        aic_str = f", AIC={self.aic:.2f}" if self.aic is not None else ""
        bic_str = f", BIC={self.bic:.2f}" if self.bic is not None else ""

        return (f"Architecture(layers={self.config['num_layers']}, "
                f"neurons={self.config['neurons']}, "
                f"activation={self.config['activation']}, "
                f"dropout={self.config['dropout']:.3f}, "
                f"batch_norm={self.config['batch_norm']}, "
                f"params={self.params:,}, flops={self.flops:,}, "
                f"accuracy={acc_str}{aic_str}{bic_str}{jic_str})")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'config': self.config,
            'flops': self.flops,
            'params': self.params,
            'accuracy': self.accuracy,
            'log_likelihood': self.log_likelihood,
            'n_samples': self.n_samples,
            'energy_joules': self.energy_joules,
            'aic': self.aic,
            'bic': self.bic,
            'jic': self.jic,
            'jic_components': self.jic_components,
        }
