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
from .flop_counter import (
    FLOPCounterPython,
    count_flops,
    get_global_counter,
    get_total_flops,
    print_summary,
    reset_counting,
    start_counting,
    stop_counting,
)
from .model_profiler import compare_models, count_model_flops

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
    "FLOPCounterPython",
    "count_flops",
    "get_global_counter",
    "get_total_flops",
    "print_summary",
    "reset_counting",
    "start_counting",
    "stop_counting",
    "compare_models",
    "count_model_flops",
]
