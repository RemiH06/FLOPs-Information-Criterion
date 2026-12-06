"""JIC: Joule Information Criterion. La fórmula está en joule_information_criterion.py."""

from .energy import EnergyMeasurement, dynamic_joules, idle_power, measure_gpu_energy
from .flops import FlopCount, count_torch_flops, sparse_linear_flops
from .hardware import HardwareProfile, detect_hardware, estimate_energy_budget
from .joule_information_criterion import (
    Candidate,
    JICResult,
    ShadowPrice,
    compare,
    evaluate,
    fic_as_special_case,
    lifecycle_cost,
    lower_convex_hull,
    pareto_frontier,
    shadow_price,
)
from .risk import aic_risk, binary_risk, categorical_risk, gaussian_risk

__all__ = [
    "Candidate",
    "JICResult",
    "ShadowPrice",
    "compare",
    "evaluate",
    "fic_as_special_case",
    "lifecycle_cost",
    "lower_convex_hull",
    "pareto_frontier",
    "shadow_price",
    "aic_risk",
    "binary_risk",
    "categorical_risk",
    "gaussian_risk",
    "EnergyMeasurement",
    "dynamic_joules",
    "idle_power",
    "measure_gpu_energy",
    "FlopCount",
    "count_torch_flops",
    "sparse_linear_flops",
    "HardwareProfile",
    "detect_hardware",
    "estimate_energy_budget",
]
