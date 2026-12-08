"""Empates con error estándar, bootstrap de la decisión y N_inf incierto."""

import math

import numpy as np
import pytest

from jic import (
    LifecycleCandidate,
    bootstrap_selection,
    cheapest_tied,
    jic_ties,
    n_inf_decisions,
    perfect_information,
    shadow_price,
)

RNG = np.random.default_rng(0)
N = 4000
BASE = RNG.exponential(0.9, N)  # deviance por ejemplo de un modelo de referencia
NOISE = RNG.normal(0, 0.05, N)
# "barato" es 0.0003 nats peor que "caro", con error pareado de ~0.0008: empate.
# "malo" es 0.2 nats peor: nunca empata.
DEV = np.column_stack([BASE, BASE + 0.0003 + NOISE - NOISE.mean(), BASE + 0.2])
NAMES = ("caro", "barato", "malo")
COSTS = (100.0, 10.0, 1.0)


# --- empates ----------------------------------------------------------------

def test_tie_within_paired_se_and_one_se_rule_picks_cheapest():
    ties = {t.name: t for t in jic_ties(DEV, COSTS, mu=0.0, names=NAMES)}
    assert ties["caro"].delta == 0 and ties["caro"].tied
    assert ties["barato"].tied
    assert not ties["malo"].tied
    assert cheapest_tied(jic_ties(DEV, COSTS, 0.0, NAMES)).name == "barato"


def test_paired_se_is_smaller_than_unpaired():
    t = {t.name: t for t in jic_ties(DEV, COSTS, 0.0, NAMES)}["barato"]
    unpaired = math.sqrt((DEV[:, 0].var(ddof=1) + DEV[:, 1].var(ddof=1)) / N)
    assert t.se < unpaired / 5


def test_clear_difference_is_not_a_tie():
    dev = np.column_stack([BASE, BASE + 0.05])
    ties = {t.name: t for t in jic_ties(dev, (1.0, 1.0), 0.0, ("a", "b"))}
    assert not ties["b"].tied


def test_cost_se_widens_the_tie():
    dev = np.column_stack([BASE, BASE])
    mu = 1e-3
    sin = {t.name: t for t in jic_ties(dev, (10.0, 12.0), mu, ("a", "b"))}["b"]
    con = {t.name: t for t in jic_ties(dev, (10.0, 12.0), mu, ("a", "b"), cost_se=(2.0, 2.0))}["b"]
    assert not sin.tied and con.tied
    assert math.isclose(con.se, mu * math.sqrt(8))


def test_ties_scale_invariant():
    j = jic_ties(DEV, COSTS, 1e-3, NAMES, cost_se=(5.0, 1.0, 0.1))
    mj = jic_ties(DEV, [c * 1000 for c in COSTS], 1e-6, NAMES, cost_se=(5000.0, 1000.0, 100.0))
    for a, b in zip(j, mj):
        assert a.name == b.name and a.tied == b.tied
        assert math.isclose(a.delta, b.delta) and math.isclose(a.se, b.se)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        jic_ties(DEV, COSTS[:2], 0.0, NAMES)


# --- bootstrap ----------------------------------------------------------------

def test_bootstrap_splits_a_tie_and_keeps_a_clear_winner():
    boot = bootstrap_selection(DEV, COSTS, 1000.0, NAMES, n_boot=300)
    p = dict(zip(NAMES, boot.p_best))
    assert math.isclose(sum(boot.p_best), 1.0)
    assert 0.1 < p["caro"] < 0.9 and 0.1 < p["barato"] < 0.9
    assert p["malo"] == 0
    clear = bootstrap_selection(DEV[:, [0, 2]], (100.0, 1.0), 1000.0, ("caro", "malo"), n_boot=100)
    assert clear.p_best == (1.0, 0.0)


def test_bootstrap_without_noise_matches_point_lp():
    from jic import Candidate

    dev = np.column_stack([BASE, BASE + 0.2])
    boot = bootstrap_selection(dev, (100.0, 1.0), 50.0, ("caro", "malo"), n_boot=50)
    assert boot.p_best == (0.0, 1.0)
    cands = [Candidate(n, float(r), c) for n, r, c in zip(("caro", "malo"), dev.mean(0), (100.0, 1.0))]
    point = shadow_price(cands, 50.0).mu
    lo, hi = boot.mu_interval(0.98)
    assert lo <= point * 1.05 and point * 0.95 <= hi


def test_bootstrap_is_reproducible():
    a = bootstrap_selection(DEV, COSTS, 50.0, NAMES, cost_cv=0.1, n_boot=50, seed=3)
    b = bootstrap_selection(DEV, COSTS, 50.0, NAMES, cost_cv=0.1, n_boot=50, seed=3)
    assert a.p_best == b.p_best and np.array_equal(a.mu, b.mu)


# --- N_inf incierto -----------------------------------------------------------

LIFE = [
    LifecycleCandidate("logistica", risk=0.62, e_train=60.0, e_inf=1e-7),
    LifecycleCandidate("mlp_chico", risk=0.58, e_train=20.0, e_inf=5e-7),
    LifecycleCandidate("mlp_grande", risk=0.55, e_train=40.0, e_inf=2e-6),
]


def test_deterministic_n_inf_makes_all_rules_agree():
    rules = n_inf_decisions(LIFE, 300.0, [1e8])
    assert {r.choice.best_single.name for r in rules} == {"mlp_grande"}
    assert len({r.choice.mu for r in rules}) == 1
    assert all(r.violation == 0 for r in rules)


def test_rules_order_by_caution():
    n = np.random.default_rng(1).lognormal(math.log(1e8), 0.6, 5000)
    rules = {r.rule: r for r in n_inf_decisions(LIFE, 300.0, n, alpha=0.05)}
    esperado, prob, robusto = rules["esperado"], rules["probabilistico"], rules["robusto"]
    assert esperado.n_inf <= prob.n_inf <= robusto.n_inf
    assert prob.violation <= 0.05 + 1e-12
    assert robusto.violation == 0
    assert esperado.choice.best_single.risk <= prob.choice.best_single.risk <= robusto.choice.best_single.risk


def test_infeasible_rule_has_no_choice():
    rules = {r.rule: r for r in n_inf_decisions(LIFE, 300.0, [1e8, 1e12])}
    assert rules["robusto"].choice is None and math.isnan(rules["robusto"].violation)


def test_perfect_information_bounds_every_rule():
    n = np.random.default_rng(2).lognormal(math.log(1e8), 0.6, 5000)
    pi = perfect_information(LIFE, 300.0, n)
    assert pi.infeasible == 0
    for r in n_inf_decisions(LIFE, 300.0, n):
        if r.violation == 0:
            assert pi.risk <= r.choice.best_single.risk
    det = perfect_information(LIFE, 300.0, [1e8])
    assert det.risk == n_inf_decisions(LIFE, 300.0, [1e8])[0].choice.best_single.risk
