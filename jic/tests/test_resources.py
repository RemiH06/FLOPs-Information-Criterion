"""Forma general: un precio sombra por recurso."""

import math
from dataclasses import replace

import pytest

from jic import (
    Candidate,
    ResourceCandidate,
    compare_resources,
    evaluate_resources,
    shadow_price,
    shadow_prices,
)

# costos: (J de entrenamiento, J por cada 1e6 predicciones)
MODELS = [
    ResourceCandidate("logistica", 0.62, (40.0, 2.0)),
    ResourceCandidate("mlp", 0.55, (300.0, 10.0)),
    ResourceCandidate("transformer", 0.40, (9000.0, 500.0)),
]


def test_k1_matches_single_resource_api():
    single = [Candidate(m.name, m.risk, m.costs[0]) for m in MODELS]
    for b in (50.0, 1000.0, 20_000.0):
        a, g = shadow_price(single, b), shadow_prices([replace(m, costs=m.costs[:1]) for m in MODELS], (b,))
        assert a.mu == pytest.approx(g.mu[0])
        assert a.lp_value == pytest.approx(g.lp_value)
        assert a.best_single.name == g.best_single.name


def test_only_the_binding_budget_gets_a_price():
    """Inferencia holgada, entrenamiento apretado: μ_inf = 0 por holgura complementaria."""
    sp = shadow_prices(MODELS, (200.0, 1e6))
    assert sp.budget_active == (True, False)
    assert sp.mu[0] > 0 and sp.mu[1] == 0.0

    sp = shadow_prices(MODELS, (1e6, 6.0))
    assert sp.budget_active == (False, True)
    assert sp.mu[0] == 0.0 and sp.mu[1] > 0


def test_mu_matches_finite_difference_per_resource():
    b, h = (5000.0, 100.0), 1e-3
    sp = shadow_prices(MODELS, b)
    for k in range(2):
        lo = list(b); lo[k] -= h
        hi = list(b); hi[k] += h
        fd = (shadow_prices(MODELS, lo).lp_value - shadow_prices(MODELS, hi).lp_value) / (2 * h)
        assert sp.mu[k] == pytest.approx(fd, rel=1e-5, abs=1e-12)


def test_rescaling_one_resource_rescales_only_its_mu():
    b = (5000.0, 100.0)
    sp = shadow_prices(MODELS, b)
    scaled = [replace(m, costs=(m.costs[0] * 1000, m.costs[1])) for m in MODELS]
    sp_mj = shadow_prices(scaled, (b[0] * 1000, b[1]))
    assert math.isclose(sp_mj.mu[0] * 1000, sp.mu[0], rel_tol=1e-9)
    assert math.isclose(sp_mj.mu[1], sp.mu[1], rel_tol=1e-9, abs_tol=1e-15)
    rank = [r.name for r in compare_resources(MODELS, sp.mu)]
    assert rank == [r.name for r in compare_resources(scaled, sp_mj.mu)]


def test_best_single_must_fit_every_budget():
    sp = shadow_prices(MODELS, (10_000.0, 50.0))
    assert sp.best_single.name == "mlp"  # el transformer cabe en entrenamiento, no en inferencia


def test_evaluate_and_validation():
    r = evaluate_resources(MODELS[0], (0.001, 0.01))
    assert r.jic == pytest.approx(0.62 + 0.04 + 0.02)
    with pytest.raises(ValueError):
        evaluate_resources(MODELS[0], (0.001,))
    with pytest.raises(ValueError):
        shadow_prices(MODELS, (1.0, 1.0))
    with pytest.raises(ValueError):
        ResourceCandidate("x", 0.1, ())
