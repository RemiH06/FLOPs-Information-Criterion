"""Riesgo, LP de presupuesto, holgura complementaria, envolvente convexa y brecha."""

import math

import numpy as np
import pytest

from jic import (
    Candidate,
    aic_risk,
    binary_risk,
    compare,
    evaluate,
    fic_as_special_case,
    lifecycle_cost,
    lower_convex_hull,
    pareto_frontier,
    shadow_price,
)

# "medio" queda por encima del segmento barato-caro: Pareto, pero no convexo.
NONCONVEX = [
    Candidate("barato", risk=1.0, cost_joules=0.0),
    Candidate("medio", risk=0.8, cost_joules=5.0),
    Candidate("caro", risk=0.0, cost_joules=10.0),
    Candidate("dominado", risk=1.2, cost_joules=8.0),
]

CONVEX = [
    Candidate("a", risk=1.0, cost_joules=0.0),
    Candidate("b", risk=0.4, cost_joules=5.0),
    Candidate("c", risk=0.2, cost_joules=10.0),
    Candidate("d", risk=0.15, cost_joules=20.0),
]


# --- riesgo ---------------------------------------------------------------

def test_binary_risk_is_twice_log_loss():
    y = np.array([1, 0, 1, 1])
    p = np.array([0.9, 0.2, 0.6, 0.7])
    log_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert math.isclose(binary_risk(y, p), 2 * log_loss)


def test_aic_risk():
    assert math.isclose(aic_risk(deviance_train=800.0, df=10, n=1000), 0.82)
    with pytest.raises(ValueError):
        aic_risk(1.0, 1, 0)


# --- fórmula ----------------------------------------------------------------

def test_evaluate_is_risk_plus_mu_cost():
    r = evaluate(Candidate("m", risk=0.3, cost_joules=50.0), mu=0.002)
    assert math.isclose(r.jic, 0.4)


def test_mu_zero_ranks_by_risk_only():
    assert compare(CONVEX, mu=0.0)[0].name == "d"


def test_negative_mu_and_cost_are_rejected():
    with pytest.raises(ValueError):
        evaluate(CONVEX[0], mu=-1.0)
    with pytest.raises(ValueError):
        Candidate("x", risk=0.1, cost_joules=-1.0)


def test_lifecycle_cost():
    assert lifecycle_cost(e_train=100.0, e_inf=0.001, n_inf=1e6) == 1100.0
    assert lifecycle_cost(e_train=100.0, e_inf=0.001, n_inf=0) == 100.0


def test_fic_is_energy_proportional_to_flops():
    assert fic_as_special_case(flops=2e9, joules_per_flop=1e-10) == pytest.approx(0.2)


# --- geometría --------------------------------------------------------------

def test_pareto_drops_dominated():
    assert [c.name for c in pareto_frontier(NONCONVEX)] == ["barato", "medio", "caro"]


def test_hull_drops_nonconvex_pareto_point():
    assert [c.name for c in lower_convex_hull(NONCONVEX)] == ["barato", "caro"]
    assert [c.name for c in lower_convex_hull(CONVEX)] == ["a", "b", "c", "d"]


def test_only_hull_wins_for_some_mu():
    rng = np.random.default_rng(1)
    cands = [Candidate(f"m{i}", float(r), float(c)) for i, (r, c) in enumerate(rng.uniform(0, 1, (40, 2)))]
    hull = {c.name for c in lower_convex_hull(cands)}
    winners = {compare(cands, mu)[0].name for mu in np.concatenate([[0.0], np.logspace(-4, 4, 2000)])}
    assert winners <= hull
    assert winners == hull  # con una malla fina, cada vértice gana en su intervalo de μ


# --- LP y dual --------------------------------------------------------------

def test_loose_budget_gives_mu_zero():
    """Holgura complementaria: si el presupuesto no se agota, μ = 0."""
    sp = shadow_price(CONVEX, budget_joules=1000.0)
    assert sp.mu == 0.0
    assert not sp.budget_active
    assert sp.best_single.name == "d"
    assert sp.duality_gap == pytest.approx(0.0, abs=1e-12)


def test_binding_budget_mu_is_hull_slope():
    sp = shadow_price(CONVEX, budget_joules=7.0)
    assert sp.budget_active
    assert sp.mu == pytest.approx((0.4 - 0.2) / (10 - 5))
    assert sum(sp.weights) == pytest.approx(1.0)


def test_mu_matches_finite_difference_of_lp_value():
    b, h = 7.0, 1e-4
    lo, hi = shadow_price(CONVEX, b - h), shadow_price(CONVEX, b + h)
    assert shadow_price(CONVEX, b).mu == pytest.approx((lo.lp_value - hi.lp_value) / (2 * h), rel=1e-6)


def test_lp_weights_live_on_the_hull():
    sp = shadow_price(NONCONVEX, budget_joules=5.0)
    w = dict(zip(sp.names, sp.weights))
    assert w["medio"] == pytest.approx(0.0, abs=1e-9)
    assert w["dominado"] == pytest.approx(0.0, abs=1e-9)
    assert sp.lp_value == pytest.approx(0.5)


def test_gap_zero_when_frontier_is_convex_at_a_vertex():
    for b in (0.0, 5.0, 10.0, 20.0):
        sp = shadow_price(CONVEX, budget_joules=b)
        assert sp.duality_gap == pytest.approx(0.0, abs=1e-9)
        assert sp.lp_value == pytest.approx(sp.best_single.risk)


def test_gap_positive_when_single_model_cannot_reach_the_hull():
    sp = shadow_price(NONCONVEX, budget_joules=5.0)
    assert sp.best_single.name == "medio"
    assert sp.duality_gap == pytest.approx(0.8 - 0.5)


def test_infeasible_budget_raises():
    with pytest.raises(ValueError):
        shadow_price([Candidate("x", 0.1, 5.0)], budget_joules=1.0)
