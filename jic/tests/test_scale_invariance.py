"""
Convierte en test ejecutable el principio "la invariancia de escala no es
negociable" (ver CLAUDE.md, seccion 3). El bug real de FIC era una constante
absoluta hardcodeada (FLOPs/10**6) en el termino lineal: cambiar de unidad de
medida sin tocar nada mas invertia el ranking entre modelos. Estos tests
verifican que JIC no tiene ese problema:

- El termino de energia (mu * Joules) es un producto fisico: es invariante a
  un cambio de unidad SIEMPRE que mu se reconvierta junto con la unidad (como
  precio-por-kg vs precio-por-g). Eso es correcto, no un bug.
- El termino de complejidad (log(FLOPs)) es invariante al ranking sin
  necesidad de reconvertir nada: un cambio de unidad solo suma una constante
  igual para todos los modelos.
- Ninguno de los dos depende de una constante absoluta elegida a mano.
"""

import math
from dataclasses import replace

import pytest

from jic.joule_information_criterion import (
    ModelObservation,
    compare,
    estimate_shadow_price,
    evaluate,
)


def _sample_observations():
    return [
        ModelObservation(name="chico", deviance=120.0, flops=1e5, energy_joules=0.8, n_params=500, n_samples=1000),
        ModelObservation(name="mediano", deviance=95.0, flops=3e5, energy_joules=2.1, n_params=1200, n_samples=1000),
        ModelObservation(name="grande", deviance=80.0, flops=9e5, energy_joules=6.5, n_params=3000, n_samples=1000),
    ]


def test_ranking_and_value_preserved_under_energy_unit_conversion():
    """Joules -> milijoules, reconvirtiendo mu: mismo ranking, mismo JIC."""
    observations = _sample_observations()
    mu_joules = 5.0
    results_joules = compare(observations, mu=mu_joules)

    factor = 1000.0  # J -> mJ
    observations_mj = [replace(o, energy_joules=o.energy_joules * factor) for o in observations]
    mu_millijoules = mu_joules / factor
    results_mj = compare(observations_mj, mu=mu_millijoules)

    assert [r.name for r in results_joules] == [r.name for r in results_mj]
    for a, b in zip(results_joules, results_mj):
        assert math.isclose(a.jic, b.jic, rel_tol=1e-9)


def test_ranking_preserved_under_flops_unit_rescaling():
    """FLOPs -> MFLOPs: solo desplaza todos los modelos igual, sin reconvertir nada."""
    observations = _sample_observations()
    mu = 5.0
    results = compare(observations, mu=mu)

    factor = 1e6  # FLOPs -> MFLOPs
    observations_scaled = [replace(o, flops=o.flops / factor) for o in observations]
    results_scaled = compare(observations_scaled, mu=mu)

    assert [r.name for r in results] == [r.name for r in results_scaled]


def test_shadow_price_requires_at_least_two_observations():
    with pytest.raises(ValueError):
        estimate_shadow_price([_sample_observations()[0]], budget_joules=1.0)


def test_shadow_price_from_pareto_frontier_is_not_bootstrap():
    observations = _sample_observations()
    estimate = estimate_shadow_price(observations, budget_joules=3.0)
    assert estimate.mu > 0
    assert estimate.is_bootstrap is False
    assert estimate.n_pareto_points == 3


def test_energy_captures_flashattention_like_case():
    """
    Mismo conteo de FLOPs, distinta energia: mismo termino de complejidad,
    distinto termino de energia. Esto es justo lo que FIC (solo FLOPs) no
    podia capturar, y es la motivacion empirica central del pivote a JIC.
    """
    atencion_estandar = ModelObservation(
        name="atencion_estandar", deviance=50.0, flops=1e9, energy_joules=10.0, n_params=1000, n_samples=1000
    )
    flash_attention = ModelObservation(
        name="flash_attention", deviance=50.0, flops=1e9, energy_joules=7.5, n_params=1000, n_samples=1000
    )

    resultado_estandar = evaluate(atencion_estandar, mu=2.0)
    resultado_flash = evaluate(flash_attention, mu=2.0)

    assert resultado_estandar.complexity_term == resultado_flash.complexity_term
    assert resultado_flash.energy_term < resultado_estandar.energy_term
    assert resultado_flash.jic < resultado_estandar.jic


def test_zero_flops_raises_instead_of_silently_returning_zero():
    """FIC viejo regresaba 0 con un warning cuando flops<=0. JIC falla fuerte:
    flops=0 casi siempre es un profiler roto, no un modelo real."""
    modelo_roto = ModelObservation(
        name="profiler_roto", deviance=50.0, flops=0.0, energy_joules=1.0, n_params=100, n_samples=1000
    )
    with pytest.raises(ValueError):
        evaluate(modelo_roto, mu=1.0)
