"""Ruta de N_inf, rangos de μ, hipervolumen y extremos, contra el LP y en dos unidades."""

import math
from dataclasses import replace

import numpy as np
import pytest

from jic import (
    Candidate,
    LifecycleCandidate,
    budget_route,
    compare,
    extremes,
    hypervolume,
    lower_convex_hull,
    mu_ranges,
    n_inf_crossing,
    shadow_price,
)

# Forma de EO: la logística (grado polinomial) cuesta más entrenarla y menos usarla.
LIFE = [
    LifecycleCandidate("logistica", risk=0.62, e_train=60.0, e_inf=1e-7),
    LifecycleCandidate("mlp_chico", risk=0.58, e_train=20.0, e_inf=5e-7),
    LifecycleCandidate("mlp_grande", risk=0.55, e_train=40.0, e_inf=2e-6),
    LifecycleCandidate("dominado", risk=0.70, e_train=90.0, e_inf=3e-6),
]

HULL = [
    Candidate("a", risk=1.0, cost_joules=1.0),
    Candidate("b", risk=0.4, cost_joules=5.0),
    Candidate("c", risk=0.2, cost_joules=10.0),
    Candidate("d", risk=0.15, cost_joules=20.0),
    Candidate("fuera", risk=0.5, cost_joules=12.0),
]


def to_mj(c: LifecycleCandidate) -> LifecycleCandidate:
    return replace(c, e_train=c.e_train * 1000, e_inf=c.e_inf * 1000)


# --- cruces de N_inf ------------------------------------------------------

def test_cost_crossing_is_delta_train_over_delta_inf():
    a, b = LIFE[0], LIFE[1]
    n = n_inf_crossing(a, b)
    assert math.isclose(n, (60.0 - 20.0) / (5e-7 - 1e-7))
    assert math.isclose(a.at(n).cost_joules, b.at(n).cost_joules)


def test_jic_crossing_ties_jic():
    a, b, mu = LIFE[0], LIFE[1], 0.002
    n = n_inf_crossing(a, b, mu)
    jic = {r.name: r.jic for r in compare([a.at(n), b.at(n)], mu)}
    assert math.isclose(jic["logistica"], jic["mlp_chico"])


def test_no_crossing_when_one_is_cheaper_everywhere():
    caro = LifecycleCandidate("caro", 0.5, e_train=10.0, e_inf=1e-6)
    barato = LifecycleCandidate("barato", 0.6, e_train=1.0, e_inf=1e-7)
    assert n_inf_crossing(caro, barato) is None
    assert n_inf_crossing(caro, replace(caro, name="gemelo", e_train=2.0)) is None


def test_budget_route_matches_lp_sweep():
    """Lo que hacía `ruta_n_inf` en EO: barrer N_inf y resolver el LP en cada punto."""
    B = 150.0
    route = budget_route(LIFE, B)
    for n in np.geomspace(1.0, route[-1].n_high, 400):
        expected = shadow_price([c.at(n) for c in LIFE], B).best_single.name
        segment = next(s for s in route if s.n_low < n <= s.n_high)
        assert segment.candidate.name == expected, n
    assert [s.candidate.name for s in route] == ["mlp_grande", "mlp_chico", "logistica"]
    assert route[0].n_low == 0.0
    assert math.isclose(route[-1].n_high, (B - 60.0) / 1e-7)


def test_budget_route_changes_exactly_where_the_winner_stops_fitting():
    route = budget_route(LIFE, 150.0)
    for seg in route[:-1]:
        assert math.isclose(seg.candidate.at(seg.n_high).cost_joules, 150.0)


def test_budget_route_free_inference_reaches_infinity_and_infeasible_raises():
    gratis = LifecycleCandidate("gratis", 0.9, e_train=1.0, e_inf=0.0)
    assert budget_route(LIFE + [gratis], 150.0)[-1].n_high == math.inf
    with pytest.raises(ValueError):
        budget_route(LIFE, 1.0)


def test_route_and_crossings_do_not_depend_on_energy_unit():
    route_j = budget_route(LIFE, 150.0)
    route_mj = budget_route([to_mj(c) for c in LIFE], 150_000.0)
    assert [s.candidate.name for s in route_j] == [s.candidate.name for s in route_mj]
    for a, b in zip(route_j, route_mj):
        assert math.isclose(a.n_high, b.n_high, rel_tol=1e-12)
    assert math.isclose(
        n_inf_crossing(LIFE[0], LIFE[1], 0.002),
        n_inf_crossing(to_mj(LIFE[0]), to_mj(LIFE[1]), 0.002 / 1000),
        rel_tol=1e-12,
    )


# --- rangos de μ ----------------------------------------------------------

def test_mu_ranges_cover_the_hull_and_chain():
    ranges = mu_ranges(HULL)
    assert [r.candidate.name for r in ranges] == ["a", "b", "c", "d"]
    assert ranges[0].mu_high == math.inf and ranges[-1].mu_low == 0.0
    for left, right in zip(ranges, ranges[1:]):
        assert left.mu_low == right.mu_high
        assert left.mu_low < left.mu_high


def test_mu_ranges_are_where_jic_picks_the_vertex():
    for r in mu_ranges(HULL):
        hi = r.mu_high if math.isfinite(r.mu_high) else 2 * r.mu_low + 1
        for mu in np.linspace(r.mu_low, hi, 7)[1:-1]:
            assert compare(HULL, mu)[0].name == r.candidate.name


def test_mu_ranges_are_consistent_with_shadow_prices():
    """B entre dos vértices: el μ del LP es la frontera común. B en un vértice: cae dentro."""
    ranges = mu_ranges(HULL)
    for left, right in zip(ranges, ranges[1:]):
        B = (left.candidate.cost_joules + right.candidate.cost_joules) / 2
        assert math.isclose(shadow_price(HULL, B).mu, left.mu_low, rel_tol=1e-9)
    for r in ranges[1:-1]:
        mu = shadow_price(HULL, r.candidate.cost_joules).mu
        assert r.mu_low - 1e-9 <= mu <= r.mu_high + 1e-9
    assert shadow_price(HULL, 100.0).mu == 0.0


def test_mu_ranges_rescale_with_the_unit():
    mj = [replace(c, cost_joules=c.cost_joules * 1000) for c in HULL]
    for a, b in zip(mu_ranges(HULL), mu_ranges(mj)):
        assert math.isclose(a.mu_low, b.mu_low * 1000, rel_tol=1e-12)
        assert a.mu_high == math.inf or math.isclose(a.mu_high, b.mu_high * 1000, rel_tol=1e-12)


# --- hipervolumen y extremos ----------------------------------------------

def test_hypervolume_by_hand():
    pts = [Candidate("x", 0.5, 1.0), Candidate("y", 0.2, 3.0), Candidate("z", 0.6, 4.0)]
    # Escalones: [1,3)×(1−0.5) + [3,5)×(1−0.2) = 1.0 + 1.6
    assert math.isclose(hypervolume(pts, (5.0, 1.0), log_cost=False), 2.6)


def test_hypervolume_log_cost_is_unit_free():
    ref = (50.0, 1.2)
    mj = [replace(c, cost_joules=c.cost_joules * 1000) for c in HULL]
    assert math.isclose(hypervolume(HULL, ref), hypervolume(mj, (ref[0] * 1000, ref[1])), rel_tol=1e-12)
    linear = hypervolume(HULL, ref, log_cost=False)
    assert math.isclose(hypervolume(mj, (ref[0] * 1000, ref[1]), log_cost=False), 1000 * linear, rel_tol=1e-12)


def test_hypervolume_grows_with_a_better_point_and_ignores_dominated():
    ref = (50.0, 1.2)
    base = hypervolume(HULL, ref)
    assert hypervolume(HULL + [Candidate("peor", 0.9, 30.0)], ref) == base
    assert hypervolume(HULL + [Candidate("mejor", 0.1, 15.0)], ref) > base


def test_extremes():
    e = extremes(HULL, mu=0.05)
    assert e.min_risk.name == "d"
    assert e.min_cost.name == "a"
    assert e.max_risk.name == "a"
    assert e.jic.name == compare(HULL, 0.05)[0].name
    assert e.jic in lower_convex_hull(HULL)
