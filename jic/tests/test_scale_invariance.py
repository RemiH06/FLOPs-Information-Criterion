"""
"La invariancia de escala no es negociable" (CLAUDE.md, sección 3), como test.
Cambiar de unidad de energía o del tamaño de validación no puede cambiar qué
modelo gana.
"""

import math
from dataclasses import replace

import numpy as np

from jic import Candidate, binary_risk, categorical_risk, compare, gaussian_risk, shadow_price

CANDIDATES = [
    Candidate("chico", risk=0.70, cost_joules=10.0),
    Candidate("mediano", risk=0.45, cost_joules=40.0),
    Candidate("grande", risk=0.40, cost_joules=200.0),
]


def test_joules_to_millijoules_reconverting_mu_keeps_ranking_and_value():
    mu = 0.004
    in_j = compare(CANDIDATES, mu)
    in_mj = compare([replace(c, cost_joules=c.cost_joules * 1000) for c in CANDIDATES], mu / 1000)
    assert [r.name for r in in_j] == [r.name for r in in_mj]
    for a, b in zip(in_j, in_mj):
        assert math.isclose(a.jic, b.jic, rel_tol=1e-12)


def test_shadow_price_converts_with_the_unit():
    """μ del LP en nats/mJ es μ en nats/J entre 1000; los pesos no cambian."""
    sp_j = shadow_price(CANDIDATES, budget_joules=25.0)
    mj = [replace(c, cost_joules=c.cost_joules * 1000) for c in CANDIDATES]
    sp_mj = shadow_price(mj, budget_joules=25_000.0)
    assert math.isclose(sp_mj.mu * 1000, sp_j.mu, rel_tol=1e-9)
    assert np.allclose(sp_j.weights, sp_mj.weights)


def test_risk_does_not_depend_on_n():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(0.05, 0.95, 500)
    assert math.isclose(binary_risk(y, p), binary_risk(np.tile(y, 7), np.tile(p, 7)))

    proba = rng.dirichlet(np.ones(4), 300)
    yc = rng.integers(0, 4, 300)
    assert math.isclose(categorical_risk(yc, proba), categorical_risk(np.tile(yc, 3), np.tile(proba, (3, 1))))

    yr = rng.normal(size=200)
    yhat = yr + rng.normal(scale=0.3, size=200)
    assert math.isclose(gaussian_risk(yr, yhat), gaussian_risk(np.tile(yr, 5), np.tile(yhat, 5)))
    assert math.isclose(gaussian_risk(yr, yhat, sigma=0.3), gaussian_risk(np.tile(yr, 5), np.tile(yhat, 5), sigma=0.3))


def test_flashattention_case_same_risk_less_energy_wins():
    """Mismos FLOPs y riesgo, menos energía: FIC empataba, JIC no."""
    estandar = Candidate("atencion_estandar", risk=0.5, cost_joules=100.0)
    flash = Candidate("flash_attention", risk=0.5, cost_joules=75.0)
    assert compare([estandar, flash], mu=0.01)[0].name == "flash_attention"
