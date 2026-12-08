"""
Riesgo por ejemplo: la deviance media (-2·log L / n), en nats de deviance por
ejemplo. Es el término r̂(m) de JIC v2.

Por qué por ejemplo y no la deviance total: la deviance total crece con n, así
que el precio sombra μ (nats por ejemplo por Joule) cambiaba con el tamaño del conjunto de
validación. Dividida entre n, r̂ estima la deviance esperada de una predicción
nueva y μ deja de depender de n.

Por qué no hay término 2k en el criterio: 2k es la corrección de sesgo de
Akaike para la deviance *de entrenamiento*. Con deviance de validación sobra.
Si un modelo solo se evalúa en entrenamiento (la logística del curso), la
corrección vive aquí, en `aic_risk`, y no en la fórmula de JIC.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

_EPS = 1e-15


def _check_same_length(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true está vacío: no hay ejemplos para estimar el riesgo.")
    if len(y_pred) != n:
        raise ValueError(f"y_true tiene {n} ejemplos y la predicción {len(y_pred)}.")
    return n


def gaussian_risk(
    y_true: np.ndarray, y_pred: np.ndarray, sigma: Optional[float] = None
) -> float:
    """
    Deviance gaussiana media: log(2πσ²) + MSE/σ².

    Sin `sigma` se usa el estimador de máxima verosimilitud σ² = MSE, y queda
    log(2π·MSE) + 1. Para riesgo fuera de muestra conviene pasar el σ estimado
    en entrenamiento.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    _check_same_length(y_true, y_pred)
    mse = float(np.mean((y_true - y_pred) ** 2))
    variance = mse if sigma is None else sigma**2
    if variance <= 0:
        raise ValueError(
            "σ² resultó 0: con ajuste perfecto la verosimilitud gaussiana no está definida."
        )
    return math.log(2 * math.pi * variance) + mse / variance


def binary_risk(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Deviance binaria media (2 × log loss). `p_pred` es P(y=1)."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), _EPS, 1 - _EPS)
    _check_same_length(y_true, p)
    return -2.0 * float(np.mean(y_true * np.log(p) + (1 - y_true) * np.log1p(-p)))


def categorical_risk(y_true: np.ndarray, proba: np.ndarray) -> float:
    """
    Deviance categórica media (2 × entropía cruzada). `y_true` son índices de
    clase o one-hot; `proba` es (n, clases).
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    idx = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true.astype(int)
    n = _check_same_length(idx, proba)
    p = np.clip(proba[np.arange(n), idx], _EPS, 1.0)
    return -2.0 * float(np.mean(np.log(p)))


def aic_risk(deviance_train: float, df: float, n: int) -> float:
    """
    AIC/n = (D_train + 2·df)/n: estimador del riesgo fuera de muestra a partir
    de la deviance *total* de entrenamiento. En lasso y elastic net, `df` es el
    número de coeficientes distintos de cero (Zou, Hastie y Tibshirani 2007).
    """
    if n <= 0:
        raise ValueError(f"n debe ser > 0, se recibió {n}.")
    if df < 0:
        raise ValueError(f"df no puede ser negativo, se recibió {df}.")
    return (deviance_train + 2.0 * df) / n
