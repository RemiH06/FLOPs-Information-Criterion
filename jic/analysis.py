"""
Análisis sobre la envolvente: qué modelo gana según N_inf, cuánto puede moverse μ
antes de cambiar la elección, hipervolumen y extremos. Funciones puras sobre los
tipos de `joule_information_criterion`; la fórmula no vive aquí.

Unidades: r̂ en nats por ejemplo, energía en Joules, μ en nats por ejemplo por
Joule, N_inf en predicciones. Ningún resultado de este módulo depende de la
unidad de energía salvo μ, que se reescala con ella.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .joule_information_criterion import (
    Candidate,
    compare,
    lifecycle_cost,
    lower_convex_hull,
    pareto_frontier,
)


# ---------------------------------------------------------------------------
# N_inf: ciclo de vida
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LifecycleCandidate:
    """Un modelo con su energía de entrenamiento (J) y por predicción (J) separadas."""

    name: str
    risk: float
    e_train: float
    e_inf: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.risk):
            raise ValueError(f"'{self.name}': risk debe ser finito, se recibió {self.risk}.")
        if not all(math.isfinite(e) and e >= 0 for e in (self.e_train, self.e_inf)):
            raise ValueError(
                f"'{self.name}': e_train y e_inf deben ser finitos y >= 0 "
                f"(se recibió {self.e_train}, {self.e_inf})."
            )

    def at(self, n_inf: float) -> Candidate:
        """El candidato de un solo recurso con C = E_train + N_inf·e_inf."""
        return Candidate(self.name, self.risk, lifecycle_cost(self.e_train, self.e_inf, n_inf))


def n_inf_crossing(
    a: LifecycleCandidate, b: LifecycleCandidate, mu: float | None = None
) -> float | None:
    """
    N_inf en que `a` y `b` empatan; None si no empatan para ningún N_inf > 0.

    Sin μ, empate de costo: N* = ΔE_train / Δe_inf, el punto en que el modelo de
    entrenamiento barato y predicción cara deja de ser el más barato. Con μ,
    empate de JIC: r̂_a + μ·C_a(N) = r̂_b + μ·C_b(N).
    """
    if mu is not None and mu <= 0:
        raise ValueError(f"μ debe ser > 0 para que N_inf importe, se recibió {mu}.")
    de_inf = a.e_inf - b.e_inf
    if de_inf == 0:
        return None
    gap = b.e_train - a.e_train
    if mu is not None:
        gap += (b.risk - a.risk) / mu
    n = gap / de_inf
    return n if n > 0 else None


@dataclass(frozen=True)
class RouteSegment:
    """El modelo único que elige el presupuesto para n_low < N_inf ≤ n_high."""

    n_low: float
    n_high: float
    candidate: LifecycleCandidate


def budget_route(
    candidates: Sequence[LifecycleCandidate], budget_joules: float
) -> tuple[RouteSegment, ...]:
    """
    Con presupuesto de vida B fijo, qué modelo único gana (menor r̂ con C ≤ B) en
    cada tramo de N_inf. Es exacto: el modelo i cabe mientras
    N_inf ≤ (B − E_train) / e_inf, así que la elección solo cambia en esos
    umbrales. Coincide con `shadow_price(..).best_single` en cada N_inf.

    El primer tramo incluye N_inf = 0. Pasado el último tramo ningún modelo cabe;
    si un modelo no gasta en inferencia, el último tramo llega a infinito.
    """
    if budget_joules < 0:
        raise ValueError(f"El presupuesto debe ser >= 0, se recibió {budget_joules}.")

    def n_max(c: LifecycleCandidate) -> float:
        if c.e_train > budget_joules:
            return -math.inf
        return math.inf if c.e_inf == 0 else (budget_joules - c.e_train) / c.e_inf

    limits = {c.name: n_max(c) for c in candidates}
    if not any(v >= 0 for v in limits.values()):
        raise ValueError(f"Presupuesto infactible: ningún candidato cabe en {budget_joules} J.")

    # Desempate como `shadow_prices`: el primero en el orden recibido.
    def winner(n: float) -> LifecycleCandidate:
        feasible = [c for c in candidates if limits[c.name] >= n]
        return min(feasible, key=lambda c: c.risk)

    cuts = sorted({v for v in limits.values() if v >= 0})
    segments: list[RouteSegment] = []
    low = 0.0
    for high in cuts:
        best = winner(high)
        if segments and segments[-1].candidate is best:
            segments[-1] = RouteSegment(segments[-1].n_low, high, best)
        else:
            segments.append(RouteSegment(low, high, best))
        low = high
    return tuple(segments)


# ---------------------------------------------------------------------------
# μ: estabilidad de la elección
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MuRange:
    """
    El vértice minimiza r̂ + μ·C para mu_low ≤ μ ≤ mu_high (nats por ejemplo
    por J). Los extremos son las pendientes hacia sus vecinos en la envolvente;
    en un extremo el vértice empata con el vecino.
    """

    candidate: Candidate
    mu_low: float
    mu_high: float


def mu_ranges(candidates: Sequence[Candidate]) -> tuple[MuRange, ...]:
    """
    Intervalo de μ en que cada vértice de la envolvente convexa inferior es la
    elección de JIC, ordenados por costo. El más barato llega a μ = ∞ y el de
    menor riesgo baja a μ = 0. Con el presupuesto B entre los costos de dos
    vértices vecinos, el μ del LP es la frontera común de sus intervalos.
    """
    hull = lower_convex_hull(candidates)

    def slope(left: Candidate, right: Candidate) -> float:
        return (left.risk - right.risk) / (right.cost_joules - left.cost_joules)

    return tuple(
        MuRange(
            c,
            mu_low=slope(c, hull[i + 1]) if i + 1 < len(hull) else 0.0,
            mu_high=slope(hull[i - 1], c) if i > 0 else math.inf,
        )
        for i, c in enumerate(hull)
    )


# ---------------------------------------------------------------------------
# Resumen de un conjunto de candidatos
# ---------------------------------------------------------------------------

def hypervolume(
    candidates: Sequence[Candidate],
    reference: tuple[float, float],
    *,
    log_cost: bool = True,
) -> float:
    """
    Área dominada por la frontera de Pareto hasta `reference` = (costo en J,
    r̂), minimizando ambos. Con `log_cost` el eje de costo es log10(C): el área
    no cambia al cambiar de unidad de energía y no la dominan los modelos
    caros. Para comparar dos búsquedas, usar la misma referencia en ambas.
    """
    if log_cost and (reference[0] <= 0 or any(c.cost_joules <= 0 for c in candidates)):
        raise ValueError("Con log_cost, los costos y la referencia deben ser > 0.")
    to_x = math.log10 if log_cost else float
    ref_x, ref_y = to_x(reference[0]), reference[1]
    front = [
        (to_x(c.cost_joules), c.risk)
        for c in pareto_frontier(candidates)
        if to_x(c.cost_joules) < ref_x and c.risk < ref_y
    ]
    xs = [x for x, _ in front[1:]] + [ref_x]
    return sum((x_next - x) * (ref_y - y) for (x, y), x_next in zip(front, xs))


@dataclass(frozen=True)
class Extremes:
    """Qué gana según lo que se optimice."""

    min_risk: Candidate      # μ = 0: solo riesgo
    jic: Candidate           # balance con el μ dado
    min_cost: Candidate      # solo energía: el más barato de la frontera de Pareto
    max_risk: Candidate      # referencia de lo peor medido


def extremes(candidates: Sequence[Candidate], mu: float) -> Extremes:
    if not candidates:
        raise ValueError("Se necesita al menos un candidato.")
    jic_name = compare(candidates, mu)[0].name
    return Extremes(
        min_risk=min(candidates, key=lambda c: (c.risk, c.cost_joules)),
        jic=next(c for c in candidates if c.name == jic_name),
        min_cost=pareto_frontier(candidates)[0],
        max_risk=max(candidates, key=lambda c: c.risk),
    )
