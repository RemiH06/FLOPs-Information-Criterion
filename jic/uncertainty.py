"""
Incertidumbre en la decisión de JIC: en r̂ (muestra de validación), en la energía
medida y en N_inf. Funciones puras sobre los tipos de `joule_information_criterion`
y `analysis`; la fórmula no vive aquí.

- r̂ es una media de deviances por ejemplo, así que su error se estima de esas
  deviances. Dos modelos evaluados en los mismos ejemplos se comparan con la
  diferencia pareada, que suele tener mucho menos error que cada r̂ por separado.
- `jic_ties`: empates dentro de z errores estándar con μ dado; `cheapest_tied` es la
  regla de un error estándar (Breiman et al. 1984) con energía en vez de complejidad.
- `bootstrap_selection`: remuestrea ejemplos (pareado) y energía, y repite todo el
  LP: frecuencia con que cada modelo gana o queda en la envolvente, y la
  distribución de μ.
- `n_inf_decisions`: N_inf incierto. C es lineal en N_inf, así que cada regla
  (esperado, probabilístico, robusto) se reduce a evaluar en un N efectivo.

Unidades: deviances y r̂ en nats por ejemplo, energía en Joules, μ en nats por
ejemplo por Joule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import LifecycleCandidate
from .joule_information_criterion import Candidate, ShadowPrice, lower_convex_hull, shadow_price


def _check_deviances(deviances: np.ndarray, names: Sequence[str], costs: np.ndarray) -> np.ndarray:
    dev = np.asarray(deviances, dtype=float)
    if dev.ndim != 2 or dev.shape[0] < 2:
        raise ValueError(f"deviances debe ser (ejemplos, modelos) con al menos 2 ejemplos, se recibió {dev.shape}.")
    if not (dev.shape[1] == len(names) == len(costs)):
        raise ValueError(
            f"{dev.shape[1]} columnas de deviance, {len(names)} nombres y {len(costs)} costos: deben coincidir."
        )
    return dev


# ---------------------------------------------------------------------------
# Empates con μ dado
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tie:
    """
    delta: JIC(modelo) − JIC(ganador), nats por ejemplo (≥ 0).
    se: error estándar de delta: diferencia pareada de deviances y, si se da,
        error de la energía de ambos modelos multiplicado por μ.
    tied: delta ≤ z·se. El ganador empata consigo mismo.
    """

    name: str
    risk: float
    cost_joules: float
    jic: float
    delta: float
    se: float
    tied: bool


def jic_ties(
    deviances: np.ndarray,
    costs: Sequence[float],
    mu: float,
    names: Sequence[str],
    *,
    cost_se: Sequence[float] | None = None,
    z: float = 1.0,
) -> tuple[Tie, ...]:
    """
    Cada modelo contra el ganador de JIC con el μ dado, ordenados por JIC.
    `deviances` es (ejemplos, modelos): la deviance de cada ejemplo de validación,
    los mismos ejemplos para todos. `cost_se` es el error estándar de cada costo
    (de repetir la medición); sin él la energía se toma como exacta.
    """
    if mu < 0:
        raise ValueError(f"μ es un precio sombra y no puede ser negativo, se recibió {mu}.")
    if z < 0:
        raise ValueError(f"z debe ser >= 0, se recibió {z}.")
    c = np.asarray(costs, dtype=float)
    dev = _check_deviances(deviances, names, c)
    c_se = np.zeros_like(c) if cost_se is None else np.asarray(cost_se, dtype=float)
    n = dev.shape[0]
    risk = dev.mean(axis=0)
    jic = risk + mu * c
    w = int(np.argmin(jic))
    diff = dev - dev[:, [w]]
    se = np.sqrt(diff.var(axis=0, ddof=1) / n + mu**2 * (c_se**2 + c_se[w] ** 2))
    se[w] = 0.0
    delta = jic - jic[w]
    ties = (
        Tie(names[i], float(risk[i]), float(c[i]), float(jic[i]), float(delta[i]), float(se[i]),
            bool(delta[i] <= z * se[i]))
        for i in range(len(names))
    )
    return tuple(sorted(ties, key=lambda t: t.jic))


def cheapest_tied(ties: Sequence[Tie]) -> Tie:
    """Regla de un error estándar: entre los que empatan con el ganador, el más barato."""
    return min((t for t in ties if t.tied), key=lambda t: (t.cost_joules, t.jic))


# ---------------------------------------------------------------------------
# Bootstrap de la decisión completa (LP incluido)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SelectionBootstrap:
    """
    p_best: fracción de remuestras en que cada modelo es el modelo único de menor
        r̂ que cabe en B (`ShadowPrice.best_single`).
    p_hull: fracción en que es vértice de la envolvente convexa inferior.
    mu: el μ del LP en cada remuestra.
    """

    names: tuple[str, ...]
    p_best: tuple[float, ...]
    p_hull: tuple[float, ...]
    mu: np.ndarray

    def mu_interval(self, level: float = 0.9) -> tuple[float, float]:
        q = (1 - level) / 2
        return float(np.quantile(self.mu, q)), float(np.quantile(self.mu, 1 - q))


def bootstrap_selection(
    deviances: np.ndarray,
    costs: Sequence[float],
    budget_joules: float,
    names: Sequence[str],
    *,
    cost_cv: float | Sequence[float] = 0.0,
    n_boot: int = 1000,
    seed: int = 0,
) -> SelectionBootstrap:
    """
    Remuestrea ejemplos de validación con reemplazo (las mismas filas para todos los
    modelos) y, si `cost_cv` > 0, multiplica cada costo por ruido lognormal con ese
    coeficiente de variación (el de repetir la medición). En cada remuestra resuelve
    el LP de presupuesto. Un modelo que gana en casi todas las remuestras es una
    elección estable; dos que se reparten las victorias son un empate.
    """
    if n_boot < 1:
        raise ValueError(f"n_boot debe ser >= 1, se recibió {n_boot}.")
    c = np.asarray(costs, dtype=float)
    dev = _check_deviances(deviances, names, c)
    cv = np.broadcast_to(np.asarray(cost_cv, dtype=float), c.shape)
    if (cv < 0).any():
        raise ValueError("cost_cv no puede ser negativo.")
    sigma = np.sqrt(np.log1p(cv**2))  # lognormal con media 1 y ese CV
    rng = np.random.default_rng(seed)
    n, m = dev.shape
    best, hull = np.zeros(m), np.zeros(m)
    mus = np.empty(n_boot)
    index = {name: i for i, name in enumerate(names)}
    for b in range(n_boot):
        risk = dev[rng.integers(0, n, n)].mean(axis=0)
        cost = c * np.exp(rng.normal(-(sigma**2) / 2, sigma))
        cands = [Candidate(names[i], float(risk[i]), float(cost[i])) for i in range(m)]
        try:
            sp = shadow_price(cands, budget_joules)
        except ValueError:  # con ruido de energía, B puede quedar sin candidatos
            mus[b] = math.nan
            continue
        best[index[sp.best_single.name]] += 1
        for v in lower_convex_hull(cands):
            hull[index[v.name]] += 1
        mus[b] = sp.mu
    return SelectionBootstrap(
        names=tuple(names),
        p_best=tuple(float(x) for x in best / n_boot),
        p_hull=tuple(float(x) for x in hull / n_boot),
        mu=mus[~np.isnan(mus)],
    )


# ---------------------------------------------------------------------------
# N_inf incierto
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NInfDecision:
    """
    rule: 'esperado' (E[N]), 'probabilistico' (cuantil 1 − α) o 'robusto' (máximo).
    n_inf: el N efectivo en que se resolvió el LP.
    choice: el LP en ese N (μ, mezcla, modelo único); None si ningún modelo cabe.
    violation: P(E_train + N·e_inf > B) del modelo único elegido, con las muestras
        de N; NaN sin elección.
    """

    rule: str
    n_inf: float
    choice: ShadowPrice | None
    violation: float


def n_inf_decisions(
    candidates: Sequence[LifecycleCandidate],
    budget_joules: float,
    n_inf_samples: Sequence[float],
    *,
    alpha: float = 0.05,
) -> tuple[NInfDecision, ...]:
    """
    Tres reglas para un N_inf incierto, dado como muestras (de una distribución, de
    escenarios o un solo valor si se conoce).

    Como C = E_train + N·e_inf es lineal y creciente en N, también para una mezcla
    del LP, la restricción P(C ≤ B) ≥ 1 − α equivale a C(q_{1−α}) ≤ B, y la robusta
    a C(N_max) ≤ B. Con presupuesto sobre el costo esperado, C(E[N]) ≤ B. Con N
    determinista las tres coinciden.
    """
    n = np.asarray(n_inf_samples, dtype=float)
    if n.size == 0 or (n < 0).any() or not np.isfinite(n).all():
        raise ValueError("n_inf_samples debe tener al menos una muestra, finitas y >= 0.")
    if not 0 <= alpha < 1:
        raise ValueError(f"alpha debe estar en [0, 1), se recibió {alpha}.")
    by_name = {c.name: c for c in candidates}
    rules = (
        ("esperado", float(n.mean())),
        ("probabilistico", float(np.quantile(n, 1 - alpha))),
        ("robusto", float(n.max())),
    )
    out = []
    for rule, n_eff in rules:
        try:
            sp = shadow_price([c.at(n_eff) for c in candidates], budget_joules)
        except ValueError:  # la regla pide más de lo que B permite: sin elección
            out.append(NInfDecision(rule, n_eff, None, math.nan))
            continue
        chosen = by_name[sp.best_single.name]
        violation = float(np.mean(chosen.e_train + n * chosen.e_inf > budget_joules))
        out.append(NInfDecision(rule, n_eff, sp, violation))
    return tuple(out)


@dataclass(frozen=True)
class PerfectInformation:
    """
    risk: E[r̂] si se eligiera conociendo N_inf (el mejor modelo que cabe en cada
        muestra), sobre las muestras en que alguno cabe.
    infeasible: fracción de muestras en que ningún modelo cabe en B.
    """

    risk: float
    infeasible: float


def perfect_information(
    candidates: Sequence[LifecycleCandidate], budget_joules: float, n_inf_samples: Sequence[float]
) -> PerfectInformation:
    """
    Cota de lo que vale saber N_inf: r̂ de una regla de `n_inf_decisions` menos este
    `risk` es lo que se paga por decidir antes de saberlo (valor de la información
    perfecta, en nats por ejemplo).
    """
    n = np.asarray(n_inf_samples, dtype=float)
    if n.size == 0:
        raise ValueError("n_inf_samples debe tener al menos una muestra.")
    e_train = np.array([c.e_train for c in candidates])[:, None]
    e_inf = np.array([c.e_inf for c in candidates])[:, None]
    risk = np.array([c.risk for c in candidates])[:, None]
    fits = e_train + n[None, :] * e_inf <= budget_joules
    feasible = fits.any(axis=0)
    if not feasible.any():
        raise ValueError(f"Presupuesto infactible: ningún candidato cabe en {budget_joules} J para ningún N_inf.")
    best = np.where(fits, risk, np.inf).min(axis=0)
    return PerfectInformation(float(best[feasible].mean()), float(1 - feasible.mean()))
