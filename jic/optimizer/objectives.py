"""
Objective functions for neural architecture optimization.

InformationCriterion (AIC/BIC) y JICObjective NO reimplementan ninguna
formula: JICObjective delega en jic.joule_information_criterion, que es la
unica fuente de verdad de JIC (ver ese modulo para la derivacion completa).
Antes habia dos implementaciones independientes de la misma formula (esta y
fic/flop_counter/flop_information_criterion.py); quedarse con una sola evita
que se desincronicen entre si al ajustar coeficientes.
"""
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from ..joule_information_criterion import ModelObservation, evaluate as evaluate_jic


class Objective(ABC):
    """Base class for optimization objectives."""

    def __init__(self, weight: float = 1.0, minimize: bool = True):
        self.weight = weight
        self.minimize = minimize

    @abstractmethod
    def evaluate(self, architecture: Any) -> float:
        """Evaluate the objective for a given architecture."""
        pass


class FLOPsObjective(Objective):
    """Minimize FLOPs."""

    def __init__(self, target: float = None, weight: float = 1.0):
        super().__init__(weight=weight, minimize=True)
        self.target = target  # Optional target FLOPs

    def evaluate(self, architecture: Any) -> float:
        """Return FLOPs (normalized if target is set)."""
        flops = architecture.flops
        if self.target:
            return abs(flops - self.target) / self.target
        return flops


class ParamsObjective(Objective):
    """Minimize number of parameters."""

    def __init__(self, weight: float = 1.0):
        super().__init__(weight=weight, minimize=True)

    def evaluate(self, architecture: Any) -> float:
        """Return number of parameters."""
        return architecture.params


class AccuracyObjective(Objective):
    """Maximize validation accuracy and compute log-likelihood."""

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        weight: float = 1.0,
        epochs: int = 5,
        batch_size: int = 64,
        lr: float = 0.001,
        task: str = 'classification'  # 'classification' or 'regression'
    ):
        super().__init__(weight=weight, minimize=False)
        self.task = task
        self.X_train = torch.FloatTensor(X_train)

        if task == 'classification':
            self.y_train = torch.LongTensor(y_train)
        else:  # regression
            self.y_train = torch.FloatTensor(y_train).unsqueeze(1) if y_train.ndim == 1 else torch.FloatTensor(y_train)

        # If no validation set, use 20% of training
        if X_val is None:
            n_val = int(0.2 * len(X_train))
            self.X_val = self.X_train[-n_val:]
            self.y_val = self.y_train[-n_val:]
            self.X_train = self.X_train[:-n_val]
            self.y_train = self.y_train[:-n_val]
        else:
            self.X_val = torch.FloatTensor(X_val)
            if task == 'classification':
                self.y_val = torch.LongTensor(y_val)
            else:  # regression
                self.y_val = torch.FloatTensor(y_val).unsqueeze(1) if y_val.ndim == 1 else torch.FloatTensor(y_val)

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.n_samples = len(self.X_train)

    def evaluate(self, architecture: Any) -> float:
        """Train model and return validation accuracy + compute log-likelihood."""
        model = architecture.model.to(self.device)

        # Create data loaders
        train_dataset = TensorDataset(self.X_train, self.y_train)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        # Training
        if self.task == 'classification':
            criterion = nn.CrossEntropyLoss()
        else:  # regression
            criterion = nn.MSELoss()

        optimizer = optim.Adam(model.parameters(), lr=self.lr)

        model.train()
        for epoch in range(self.epochs):
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_X = self.X_val.to(self.device)
            val_y = self.y_val.to(self.device)
            outputs = model(val_X)

            if self.task == 'classification':
                _, predicted = torch.max(outputs, 1)
                accuracy = (predicted == val_y).float().mean().item()

                # Log-likelihood for classification
                log_probs = torch.log_softmax(outputs, dim=1)
                log_likelihood = log_probs[range(len(val_y)), val_y].sum().item()

            else:  # regression
                # R² score for regression
                ss_res = ((val_y - outputs) ** 2).sum().item()
                ss_tot = ((val_y - val_y.mean()) ** 2).sum().item()

                if ss_tot > 1e-8:
                    accuracy = 1 - (ss_res / ss_tot)
                else:
                    accuracy = 0.0

                # Log-likelihood for regression (assuming Gaussian)
                # log L = -n/2 * log(2π) - n/2 * log(σ²) - 1/(2σ²) * Σ(y - ŷ)²
                mse = ((val_y - outputs) ** 2).mean().item()
                var = max(mse, 1e-8)  # Prevent log(0)
                n = len(val_y)
                log_likelihood = -0.5 * n * np.log(2 * np.pi) - 0.5 * n * np.log(var) - ss_res / (2 * var)

        architecture.accuracy = accuracy
        architecture.log_likelihood = log_likelihood
        architecture.n_samples = self.n_samples

        return accuracy


class InformationCriterion(Objective):
    """Calcula AIC o BIC. Para el criterio energetico usar JICObjective."""

    def __init__(self, criterion_type: str = 'aic', weight: float = 1.0):
        super().__init__(weight=weight, minimize=True)
        self.criterion_type = criterion_type.lower()
        if self.criterion_type not in ('aic', 'bic'):
            raise ValueError(
                f"criterion_type debe ser 'aic' o 'bic', se recibio {criterion_type!r}. "
                "Para el criterio energetico (antes FIC) usar JICObjective."
            )

    def evaluate(self, architecture: Any) -> float:
        if architecture.log_likelihood is None:
            raise ValueError("Architecture must have log_likelihood computed first")

        deviance = -2 * architecture.log_likelihood
        k = architecture.params
        n = getattr(architecture, 'n_samples', None) or 1000

        if self.criterion_type == 'aic':
            criterion = deviance + 2 * k
        else:  # bic
            criterion = deviance + k * np.log(n)

        setattr(architecture, self.criterion_type, criterion)
        return criterion


class AICObjective(InformationCriterion):
    """AIC objective (convenience wrapper)."""
    def __init__(self, weight: float = 1.0):
        super().__init__('aic', weight=weight)


class BICObjective(InformationCriterion):
    """BIC objective (convenience wrapper)."""
    def __init__(self, weight: float = 1.0):
        super().__init__('bic', weight=weight)


class JICObjective(Objective):
    """
    Objective de JIC (Joule Information Criterion). Delega enteramente en
    jic.joule_information_criterion.evaluate, no reimplementa la formula.

    `mu` (precio sombra, nats/Joule) es obligatorio y sin default: no se
    adivina. Se deriva con jic.joule_information_criterion.estimate_shadow_price
    a partir de arquitecturas ya evaluadas, o con un presupuesto real via
    jic.hardware.

    `architecture.energy_joules` tambien es obligatorio y sin default: JIC
    necesita una medicion real de energia. El soporte para medirla
    automaticamente por framework todavia no esta integrado aqui (ver
    CLAUDE.md seccion 6); mientras tanto hay que asignarla a mano, o usar
    jic.joule_information_criterion.fic_as_special_case(flops, joules_per_flop)
    como proxy interino explicito (nunca implicito).
    """

    def __init__(self, mu: float, k_penalty: str = 'aic', weight: float = 1.0):
        super().__init__(weight=weight, minimize=True)
        self.mu = mu
        self.k_penalty = k_penalty

    def evaluate(self, architecture: Any) -> float:
        if architecture.log_likelihood is None:
            raise ValueError("Architecture must have log_likelihood computed first")

        energy_joules: Optional[float] = getattr(architecture, 'energy_joules', None)
        if energy_joules is None:
            raise ValueError(
                "architecture.energy_joules no esta definido. JIC necesita una "
                "medicion real de energia, no la adivina: asignarla a mano o "
                "usar jic.joule_information_criterion.fic_as_special_case(flops, "
                "joules_per_flop) como proxy interino explicito."
            )

        observation = ModelObservation(
            name=architecture.config.get('name', 'architecture'),
            deviance=-2 * architecture.log_likelihood,
            flops=architecture.flops,
            energy_joules=energy_joules,
            n_params=architecture.params,
            n_samples=getattr(architecture, 'n_samples', None) or 1000,
        )
        result = evaluate_jic(observation, mu=self.mu, k_penalty=self.k_penalty)

        architecture.jic = result.jic
        architecture.jic_components = {
            'deviance_term': result.deviance_term,
            'complexity_term': result.complexity_term,
            'energy_term': result.energy_term,
            'params_term': result.params_term,
            'mu': result.mu,
            'k_penalty': result.k_penalty,
        }
        return result.jic
