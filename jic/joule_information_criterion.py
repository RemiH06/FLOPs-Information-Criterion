"""
JIC v2: Joule Information Criterion. Única fuente de verdad de la fórmula.

    JIC(m) = r̂(m) + μ·C(m)
    C(m)   = E_train + N_inf·e_inf                    (Joules)
    μ      = dual de la restricción de presupuesto del LP
             min Σ wᵢ r̂ᵢ   s.a.  Σ wᵢ Cᵢ ≤ B,  Σ wᵢ = 1,  w ≥ 0

- r̂: riesgo por ejemplo fuera de muestra (ver `jic.risk`), en nats de
  deviance por ejemplo.
- C: costo energético del ciclo de vida. `N_inf` (predicciones esperadas) es
  el tipo de cambio entre energía de entrenamiento e inferencia; `N_inf = 0`
  es el análisis de entrenamiento.
- μ (nats por ejemplo por Joule): cuánto riesgo por ejemplo vale un Joule más de
  presupuesto. Sale del dual del LP, no se elige a mano.

Qué cambió respecto a v1 (`D + log(FLOPs) + μ·E + 2k`):
- 2k contaba doble con deviance de validación y dominaba la suma. La
  corrección de Akaike vive ahora en `jic.risk.aic_risk`, para cuando solo
  hay deviance de entrenamiento.
- log(FLOPs) pesaba ~20 nats contra miles y su escala no cuadraba. Los FLOPs
  pasan al modelo físico de energía (e_flop·FLOPs + e_byte·bytes +
  P_static·t); FIC es su caso límite (ver `fic_as_special_case`).
- La deviance total hacía que μ dependiera del tamaño de validación; r̂ por
  ejemplo lo vuelve invariante.
- μ deja de ser la pendiente entre dos vecinos de la frontera: es la marginal
  de la restricción de presupuesto. Por holgura complementaria, μ = 0 cuando
  el presupuesto no se agota (eso reemplaza al fallback bootstrap de v1).

Consecuencias que el notebook usa:
- Solo los modelos de la envolvente convexa inferior de (C, r̂) pueden ganar
  JIC para algún μ ≥ 0 (`lower_convex_hull`).
- El LP puede mezclar dos modelos; elegir uno solo abre una brecha de
  dualidad (`ShadowPrice.duality_gap`), que es 0 cuando el presupuesto cae en
  un vértice de la envolvente o no se agota.
- Forma general con K recursos (`shadow_prices`): un μ_k por presupuesto.

Invariancia de escala: cambiar de J a mJ multiplica C y B por 1000 y divide μ
entre 1000. El ranking y el valor de JIC no cambian. Ninguna constante de la
fórmula depende de unidades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Candidate:
    """Un modelo ya medido: riesgo por ejemplo y costo energético en Joules."""

    name: str
    risk: float
    cost_joules: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.risk):
            raise ValueError(f"'{self.name}': risk debe ser finito, se recibió {self.risk}.")
        if not math.isfinite(self.cost_joules) or self.cost_joules < 0:
            raise ValueError(
                f"'{self.name}': cost_joules debe ser finito y >= 0, se recibió {self.cost_joules}."
            )


@dataclass(frozen=True)
class JICResult:
    name: str
    jic: float
    risk: float
    cost_joules: float
    energy_term: float
    mu: float


def lifecycle_cost(e_train: float, e_inf: float, n_inf: float) -> float:
    """C = E_train + N_inf·e_inf. `e_inf` es Joules por predicción."""
    if min(e_train, e_inf, n_inf) < 0:
        raise ValueError(
            f"e_train, e_inf y n_inf deben ser >= 0 (se recibió {e_train}, {e_inf}, {n_inf})."
        )
    return e_train + n_inf * e_inf


def evaluate(candidate: Candidate, mu: float) -> JICResult:
    if mu < 0:
        raise ValueError(f"μ es un precio sombra y no puede ser negativo, se recibió {mu}.")
    energy_term = mu * candidate.cost_joules
    return JICResult(
        name=candidate.name,
        jic=candidate.risk + energy_term,
        risk=candidate.risk,
        cost_joules=candidate.cost_joules,
        energy_term=energy_term,
        mu=mu,
    )


def compare(candidates: Sequence[Candidate], mu: float) -> tuple[JICResult, ...]:
    """Evalúa todos y los ordena por JIC ascendente (mejor primero)."""
    return tuple(sorted((evaluate(c, mu) for c in candidates), key=lambda r: r.jic))


# ---------------------------------------------------------------------------
# Geometría: frontera de Pareto y envolvente convexa inferior
# ---------------------------------------------------------------------------

def _dominates(a: Candidate, b: Candidate) -> bool:
    return (
        a.risk <= b.risk
        and a.cost_joules <= b.cost_joules
        and (a.risk < b.risk or a.cost_joules < b.cost_joules)
    )


def pareto_frontier(candidates: Sequence[Candidate]) -> tuple[Candidate, ...]:
    """No dominados en (costo, riesgo), ordenados por costo ascendente."""
    frontier = (c for c in candidates if not any(_dominates(o, c) for o in candidates))
    return tuple(sorted(frontier, key=lambda c: (c.cost_joules, c.risk)))


def _cross(o: Candidate, a: Candidate, b: Candidate) -> float:
    return (a.cost_joules - o.cost_joules) * (b.risk - o.risk) - (a.risk - o.risk) * (
        b.cost_joules - o.cost_joules
    )


def lower_convex_hull(candidates: Sequence[Candidate]) -> tuple[Candidate, ...]:
    """
    Vértices de la envolvente convexa inferior de la frontera de Pareto,
    ordenados por costo. Son los únicos modelos que minimizan r̂ + μ·C para
    algún μ ≥ 0. Los puntos colineales se descartan: pueden empatar, nunca
    ganar solos.
    """
    hull: list[Candidate] = []
    for c in pareto_frontier(candidates):
        while len(hull) >= 2 and _cross(hull[-2], hull[-1], c) <= 0:
            hull.pop()
        hull.append(c)
    return tuple(hull)


# ---------------------------------------------------------------------------
# Precio sombra: dual del LP de presupuesto
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShadowPrice:
    """
    mu: marginal de la restricción Σ wᵢ Cᵢ ≤ B, en positivo (nats por ejemplo por J).
    weights: w óptimo, en el orden de los candidatos recibidos.
    lp_value: Σ wᵢ r̂ᵢ óptimo (cota inferior de cualquier modelo único).
    best_single: el modelo único de menor riesgo con Cᵢ ≤ B.
    duality_gap: r̂(best_single) − lp_value ≥ 0. Es la brecha entre elegir un
        modelo y el dual Lagrangiano, que convexifica la frontera.
    budget_active: si la restricción se agota (holgura ≈ 0).
    """

    mu: float
    weights: tuple[float, ...]
    names: tuple[str, ...]
    lp_value: float
    best_single: Candidate
    duality_gap: float
    budget_active: bool
    budget_joules: float


def shadow_price(
    candidates: Sequence[Candidate], budget_joules: float, *, tol: float = 1e-9
) -> ShadowPrice:
    """Caso de un solo recurso (K = 1) de `shadow_prices`."""
    as_resources = [ResourceCandidate(c.name, c.risk, (c.cost_joules,)) for c in candidates]
    multi = shadow_prices(as_resources, (budget_joules,), tol=tol)
    best = candidates[as_resources.index(multi.best_single)]
    return ShadowPrice(
        mu=multi.mu[0],
        weights=multi.weights,
        names=multi.names,
        lp_value=multi.lp_value,
        best_single=best,
        duality_gap=multi.duality_gap,
        budget_active=multi.budget_active[0],
        budget_joules=budget_joules,
    )


# ---------------------------------------------------------------------------
# Forma general: un precio sombra por recurso
# ---------------------------------------------------------------------------
#
#   JIC(m) = r̂(m) + Σ_k μ_k·C_k(m)
#   μ = duales de  min Σ wᵢ r̂ᵢ  s.a.  Σ wᵢ C_kᵢ ≤ B_k (k = 1..K), Σ wᵢ = 1, w ≥ 0
#
# Cada recurso tiene sus unidades (J de entrenamiento, J de inferencia,
# segundos, memoria) y su μ_k en nats por esa unidad, así que no hace falta
# convertir recursos entre sí. K = 1 con C = E_train + N_inf·e_inf es la forma
# de arriba; separar E_train y la energía de inferencia en dos presupuestos es
# K = 2.


@dataclass(frozen=True)
class ResourceCandidate:
    """Un modelo con un costo por recurso, en el orden de los presupuestos."""

    name: str
    risk: float
    costs: tuple[float, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.risk):
            raise ValueError(f"'{self.name}': risk debe ser finito, se recibió {self.risk}.")
        if not self.costs or any(not math.isfinite(c) or c < 0 for c in self.costs):
            raise ValueError(
                f"'{self.name}': costs debe tener al menos un costo y todos finitos y >= 0, "
                f"se recibió {self.costs}."
            )


@dataclass(frozen=True)
class ResourceJICResult:
    name: str
    jic: float
    risk: float
    penalty: float  # Σ μ_k·C_k
    mu: tuple[float, ...]


@dataclass(frozen=True)
class ShadowPrices:
    """Como `ShadowPrice`, con un μ y una bandera de actividad por recurso."""

    mu: tuple[float, ...]
    weights: tuple[float, ...]
    names: tuple[str, ...]
    lp_value: float
    best_single: ResourceCandidate
    duality_gap: float
    budget_active: tuple[bool, ...]
    budgets: tuple[float, ...]


def evaluate_resources(candidate: ResourceCandidate, mu: Sequence[float]) -> ResourceJICResult:
    if len(mu) != len(candidate.costs):
        raise ValueError(
            f"'{candidate.name}' tiene {len(candidate.costs)} costos y se recibieron {len(mu)} precios."
        )
    if any(m < 0 for m in mu):
        raise ValueError(f"Los precios sombra no pueden ser negativos, se recibió {tuple(mu)}.")
    penalty = sum(m * c for m, c in zip(mu, candidate.costs))
    return ResourceJICResult(candidate.name, candidate.risk + penalty, candidate.risk, penalty, tuple(mu))


def compare_resources(
    candidates: Sequence[ResourceCandidate], mu: Sequence[float]
) -> tuple[ResourceJICResult, ...]:
    return tuple(sorted((evaluate_resources(c, mu) for c in candidates), key=lambda r: r.jic))


def shadow_prices(
    candidates: Sequence[ResourceCandidate], budgets: Sequence[float], *, tol: float = 1e-9
) -> ShadowPrices:
    if not candidates:
        raise ValueError("Se necesita al menos un candidato.")
    k = len(budgets)
    if any(len(c.costs) != k for c in candidates):
        raise ValueError(f"Cada candidato debe traer {k} costos, uno por presupuesto.")
    costs = np.array([c.costs for c in candidates]).T  # (K, m)
    risks = np.array([c.risk for c in candidates])
    b = np.asarray(budgets, dtype=float)
    feasible = (costs <= b[:, None]).all(axis=0)
    if not feasible.any():
        raise ValueError(
            f"Presupuesto infactible: ningún candidato cumple todos los presupuestos {tuple(budgets)}."
        )

    res = linprog(
        c=risks,
        A_ub=costs,
        b_ub=b,
        A_eq=np.ones((1, len(candidates))),
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"HiGHS no resolvió el LP: {res.message}")

    # HiGHS reporta d(valor)/d(b_ub) <= 0 para restricciones <= en minimización.
    mu = tuple(max(0.0, -float(m)) for m in res.ineqlin.marginals)
    slack = res.ineqlin.residual
    best_idx = int(np.flatnonzero(feasible)[np.argmin(risks[feasible])])
    lp_value = float(res.fun)

    return ShadowPrices(
        mu=mu,
        weights=tuple(float(w) for w in res.x),
        names=tuple(c.name for c in candidates),
        lp_value=lp_value,
        best_single=candidates[best_idx],
        duality_gap=max(0.0, float(risks[best_idx]) - lp_value),
        budget_active=tuple(
            bool(s <= tol * max(1.0, abs(bk))) for s, bk in zip(slack, budgets)
        ),
        budgets=tuple(float(bk) for bk in budgets),
    )


# ---------------------------------------------------------------------------
# Continuidad con FIC
# ---------------------------------------------------------------------------

def fic_as_special_case(flops: float, joules_per_flop: float) -> float:
    """
    Energía que asumía el FIC original: proporcional a FLOPs con una tasa fija.
    Es el modelo físico e_flop·FLOPs + e_byte·bytes + P_static·t con
    e_byte = P_static = 0. Sirve para reproducir resultados históricos
    alimentando `Candidate.cost_joules`; no para uso nuevo, porque no ve el
    tráfico de memoria (el caso FlashAttention).
    """
    if flops < 0 or joules_per_flop < 0:
        raise ValueError("flops y joules_per_flop deben ser >= 0.")
    return flops * joules_per_flop
