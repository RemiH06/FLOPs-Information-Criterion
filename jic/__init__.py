"""JIC: Joule Information Criterion. Ver joule_information_criterion.py para la derivacion."""

from .joule_information_criterion import (
    JICResult,
    ModelObservation,
    ShadowPriceEstimate,
    compare,
    deviance_binary,
    deviance_categorical,
    deviance_gaussian,
    estimate_shadow_price,
    evaluate,
    fic_as_special_case,
    pareto_frontier,
)
from .hardware import HardwareProfile, detect_hardware, estimate_energy_budget

__all__ = [
    "JICResult",
    "ModelObservation",
    "ShadowPriceEstimate",
    "compare",
    "deviance_binary",
    "deviance_categorical",
    "deviance_gaussian",
    "estimate_shadow_price",
    "evaluate",
    "fic_as_special_case",
    "pareto_frontier",
    "HardwareProfile",
    "detect_hardware",
    "estimate_energy_budget",
]
