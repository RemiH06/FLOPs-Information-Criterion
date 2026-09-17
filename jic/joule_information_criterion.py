"""
JIC: Joule Information Criterion.

Reemplaza al FIC original (FLOPs Information Criterion). La auditoría teórica
encontró tres problemas en FIC: colisión de nombre con el Focused Information
Criterion (Claeskens & Hjort 2003), falta de invariancia de escala (una
constante arbitraria S=10**6 en el término lineal de FLOPs invertía el
ranking entre modelos al reescalar unidades), y el penalty de parámetros
dominando la fórmula por órdenes de magnitud. Ver CLAUDE.md para el detalle
completo de la auditoría y las anclas teóricas.

Estructura de JIC:

    JIC = deviance + log(FLOPs) + mu * Energia_Joules + params_penalty(k)

Cada término tiene una justificación separada, no un solo bloque de FLOPs
mezclado con un knob de balance (lambda) como en FIC:

- `deviance` (-2*log(L)): ajuste estadístico, en nats.
- `log(FLOPs)`: complejidad computacional en el sentido de Levin (Kt) y el
  speed prior de Schmidhuber. Sin coeficiente libre: un cambio de unidad de
  FLOPs (p.ej. a MFLOPs) solo desplaza todos los modelos por la misma
  constante aditiva, así que el ranking no cambia. Esto ya era correcto en
  FIC; el problema nunca estuvo aqui.
- `mu * Energia_Joules`: precio sombra de un presupuesto energetico, derivado
  via dualidad Lagrangiana (ver `estimate_shadow_price`) en vez de una
  constante elegida a ojo. `mu` tiene unidades nats/Joule: cuantos nats de
  ajuste extra se toleran por cada Joule adicional gastado. Al ser una
  cantidad derivada de datos reales (o de un presupuesto fisico real), un
  cambio de unidad de energia se resuelve reconvirtiendo `mu`, no rompiendo
  el ranking por una constante hardcodeada.
- `params_penalty(k)`: penalizacion por numero de parametros, AIC-style (2k)
  o BIC-style (log(n)*k). Nunca un coeficiente beta arbitrario.

FLOPs y energia son entradas separadas a proposito: dos modelos pueden tener
el mismo conteo de FLOPs y distinta energia (el caso de FlashAttention, que
motiva todo el pivote de FIC a JIC). FIC, al usar solo FLOPs, no podia
capturar esa distincion; JIC si, porque el termino de energia es independiente
del termino de complejidad.

FIC se recupera como caso limite de JIC (ver `fic_as_special_case`): asumir
que la energia es proporcional a FLOPs con una tasa fija arbitraria.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np

KPenalty = Literal["aic", "bic"]


# ---------------------------------------------------------------------------
# Terminos de ajuste (deviance = -2*log(L))
# ---------------------------------------------------------------------------

def deviance_gaussian(
    y_true: np.ndarray, y_pred: np.ndarray, sigma: Optional[float] = None
) -> float:
    """-2*log(L) para regresion con errores gaussianos."""
    n = len(y_true)
    if n == 0:
        raise ValueError("y_true esta vacio; no hay datos para evaluar la verosimilitud.")
    residuals = y_true - y_pred
    rss = float(np.sum(residuals**2))
    if sigma is None:
        sigma = math.sqrt(rss / n)
    if sigma <= 0:
        raise ValueError(
            f"sigma resulto {sigma} (<=0); esto pasa con ajuste perfecto o n=0, "
            "donde la log-verosimilitud gaussiana no esta definida."
        )
    return n * math.log(2 * math.pi) + n * math.log(sigma**2) + rss / (sigma**2)


def deviance_categorical(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """-2*log(L) para clasificacion multiclase (cross-entropy)."""
    y_true_idx = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true.astype(int)
    n = len(y_true_idx)
    y_pred_clipped = np.clip(y_pred_proba, 1e-15, 1 - 1e-15)
    return -2.0 * float(np.sum(np.log(y_pred_clipped[np.arange(n), y_true_idx])))


def deviance_binary(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """-2*log(L) para clasificacion binaria."""
    y_pred_clipped = np.clip(y_pred_proba, 1e-15, 1 - 1e-15)
    return -2.0 * float(
        np.sum(
            y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped)
        )
    )


# ---------------------------------------------------------------------------
# Observaciones y frontera de Pareto (para derivar el precio sombra)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelObservation:
    """Una medicion real de un modelo evaluado. Nada de esto se adivina."""

    name: str
    deviance: float
    flops: float
    energy_joules: float
    n_params: int
    n_samples: int


def pareto_frontier(observations: Sequence[ModelObservation]) -> tuple[ModelObservation, ...]:
    """
    Modelos no dominados: ningun otro tiene deviance <= Y energia <= (con al
    menos una desigualdad estricta). Ordenados por energia ascendente.
    """
    non_dominated = []
    for candidate in observations:
        dominated = any(
            other is not candidate
            and other.deviance <= candidate.deviance
            and other.energy_joules <= candidate.energy_joules
            and (other.deviance < candidate.deviance or other.energy_joules < candidate.energy_joules)
            for other in observations
        )
        if not dominated:
            non_dominated.append(candidate)
    return tuple(sorted(non_dominated, key=lambda o: o.energy_joules))


@dataclass(frozen=True)
class ShadowPriceEstimate:
    mu: float
    is_bootstrap: bool
    n_pareto_points: int


def _bracket(
    frontier: Sequence[ModelObservation], budget_joules: float
) -> tuple[ModelObservation, ModelObservation]:
    for lo, hi in zip(frontier, frontier[1:]):
        if lo.energy_joules <= budget_joules <= hi.energy_joules:
            return lo, hi
    if budget_joules < frontier[0].energy_joules:
        return frontier[0], frontier[1]
    return frontier[-2], frontier[-1]


def estimate_shadow_price(
    observations: Sequence[ModelObservation], budget_joules: float
) -> ShadowPriceEstimate:
    """
    Estima mu (nats de deviance por Joule) como la pendiente local de la
    frontera de Pareto deviance-vs-energia, en el punto mas cercano al
    presupuesto dado. Con menos de dos puntos en la frontera (un solo modelo
    domina en ambos ejes a todos los demas) cae a un estimado bootstrap sobre
    el rango completo de las observaciones, marcado explicitamente como
    provisional via `is_bootstrap=True`: se espera refinarlo con mas
    observaciones reales conforme el proyecto avance.
    """
    if len(observations) < 2:
        raise ValueError(
            "Se necesitan al menos 2 observaciones para estimar el precio sombra: "
            "con un solo modelo no hay informacion de que tan caro es el "
            "trade-off entre ajuste y energia."
        )

    frontier = pareto_frontier(observations)
    if len(frontier) >= 2:
        lo, hi = _bracket(frontier, budget_joules)
        denom = hi.energy_joules - lo.energy_joules
        if denom == 0:
            raise ValueError(
                "Los dos puntos de la frontera de Pareto usados para el "
                "bracket tienen la misma energia; no se puede estimar una "
                "pendiente."
            )
        mu = (lo.deviance - hi.deviance) / denom
        return ShadowPriceEstimate(mu=mu, is_bootstrap=False, n_pareto_points=len(frontier))

    deviances = [o.deviance for o in observations]
    energies = [o.energy_joules for o in observations]
    e_range = max(energies) - min(energies)
    if e_range == 0:
        raise ValueError(
            "Todas las observaciones tienen la misma energia; no hay "
            "variacion para estimar un precio sombra."
        )
    mu = (max(deviances) - min(deviances)) / e_range
    return ShadowPriceEstimate(mu=mu, is_bootstrap=True, n_pareto_points=len(frontier))


# ---------------------------------------------------------------------------
# Penalizacion por numero de parametros (sin coeficiente arbitrario)
# ---------------------------------------------------------------------------

def _params_penalty(n_params: int, n_samples: int, k_penalty: KPenalty) -> float:
    if k_penalty == "aic":
        return 2.0 * n_params
    if k_penalty == "bic":
        if n_samples <= 0:
            raise ValueError("n_samples debe ser > 0 para la penalizacion BIC-style.")
        return math.log(n_samples) * n_params
    raise ValueError(f"k_penalty debe ser 'aic' o 'bic', se recibio {k_penalty!r}.")


# ---------------------------------------------------------------------------
# JIC
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JICResult:
    name: str
    jic: float
    deviance_term: float
    complexity_term: float
    energy_term: float
    params_term: float
    mu: float
    k_penalty: str


def evaluate(
    observation: ModelObservation, mu: float, k_penalty: KPenalty = "aic"
) -> JICResult:
    """Calcula JIC para una observacion ya medida (deviance/flops/energia/k)."""
    if observation.flops <= 0:
        raise ValueError(
            f"flops debe ser > 0 para el modelo '{observation.name}' "
            f"(se recibio {observation.flops}). Un conteo de FLOPs de cero "
            "casi siempre significa que el profiler no pudo medir el modelo, "
            "no que el modelo no compute nada; revisar el backend de conteo "
            "antes de confiar en este resultado."
        )
    if observation.energy_joules < 0:
        raise ValueError(
            f"energy_joules no puede ser negativo (modelo '{observation.name}', "
            f"se recibio {observation.energy_joules})."
        )

    complexity_term = math.log(observation.flops)
    energy_term = mu * observation.energy_joules
    params_term = _params_penalty(observation.n_params, observation.n_samples, k_penalty)
    jic = observation.deviance + complexity_term + energy_term + params_term

    return JICResult(
        name=observation.name,
        jic=jic,
        deviance_term=observation.deviance,
        complexity_term=complexity_term,
        energy_term=energy_term,
        params_term=params_term,
        mu=mu,
        k_penalty=k_penalty,
    )


def compare(
    observations: Sequence[ModelObservation], mu: float, k_penalty: KPenalty = "aic"
) -> tuple[JICResult, ...]:
    """Evalua varios modelos y los regresa ordenados por JIC ascendente (mejor primero)."""
    results = tuple(evaluate(obs, mu, k_penalty) for obs in observations)
    return tuple(sorted(results, key=lambda r: r.jic))


def fic_as_special_case(flops: float, joules_per_flop: float) -> float:
    """
    Recupera la energia asumida por el FIC original: proporcional a FLOPs con
    una tasa fija `joules_per_flop` (el precio sombra arbitrario que la
    auditoria teorica senalo como insuficiente). Sirve para reproducir o
    comparar contra resultados historicos de FIC, alimentando el resultado a
    `ModelObservation.energy_joules`; no es para uso nuevo.
    """
    return flops * joules_per_flop
