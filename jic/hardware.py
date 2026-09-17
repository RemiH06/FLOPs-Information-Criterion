"""
Perfil de hardware para estimar presupuestos de energia (Joules) a partir de
las capacidades reales de la maquina que ejecuta el modelo, en vez de un
numero elegido a ojo.

Limitacion conocida: no existe una API estandar multiplataforma para leer el
TDP de CPU directamente del sistema operativo. El GPU si expone su limite de
potencia real via NVML (funciona en Windows y Linux para tarjetas NVIDIA).
Windows no expone RAPL de forma nativa, asi que medir potencia de CPU en vivo
ahi requeriria un driver externo (LibreHardwareMonitor, Intel Power Gadget).
Por eso `cpu_tdp_watts` queda en None salvo que se proporcione manualmente
(de la hoja de datos del CPU).
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Optional

try:
    import psutil

    _psutil_available = True
except ImportError:
    _psutil_available = False

try:
    import pynvml

    _pynvml_available = True
except ImportError:
    _pynvml_available = False


@dataclass(frozen=True)
class HardwareProfile:
    cpu_name: Optional[str]
    cpu_cores_physical: Optional[int]
    cpu_cores_logical: Optional[int]
    cpu_tdp_watts: Optional[float]
    gpu_name: Optional[str]
    gpu_power_limit_watts: Optional[float]
    gpu_count: int
    total_ram_bytes: Optional[int]


def detect_hardware(cpu_tdp_watts: Optional[float] = None) -> HardwareProfile:
    """
    Detecta lo que el sistema operativo expone realmente.

    cpu_tdp_watts: si se conoce el TDP del CPU (de su hoja de datos), pasarlo
    aqui explicitamente. No se adivina ni se busca en una tabla interna.
    """
    cpu_name = platform.processor() or None
    cpu_cores_physical = psutil.cpu_count(logical=False) if _psutil_available else None
    cpu_cores_logical = psutil.cpu_count(logical=True) if _psutil_available else None
    total_ram_bytes = psutil.virtual_memory().total if _psutil_available else None

    gpu_name = None
    gpu_power_limit_watts = None
    gpu_count = 0
    if _pynvml_available:
        try:
            pynvml.nvmlInit()
            gpu_count = pynvml.nvmlDeviceGetCount()
            if gpu_count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = name.decode() if isinstance(name, bytes) else name
                gpu_power_limit_watts = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
        except pynvml.NVMLError:
            pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass

    return HardwareProfile(
        cpu_name=cpu_name,
        cpu_cores_physical=cpu_cores_physical,
        cpu_cores_logical=cpu_cores_logical,
        cpu_tdp_watts=cpu_tdp_watts,
        gpu_name=gpu_name,
        gpu_power_limit_watts=gpu_power_limit_watts,
        gpu_count=gpu_count,
        total_ram_bytes=total_ram_bytes,
    )


def estimate_energy_budget(
    hardware: HardwareProfile,
    duration_seconds: float,
    *,
    include_cpu: bool = True,
    include_gpu: bool = True,
) -> float:
    """
    Presupuesto energetico (Joules) = potencia disponible * duracion.

    Usa gpu_power_limit_watts (real, via NVML) y cpu_tdp_watts si esta
    disponible (nunca se inventa). Lanza ValueError si ninguna fuente de
    potencia esta disponible, en vez de regresar un numero silencioso.
    """
    watts = 0.0
    found_source = False

    if include_cpu and hardware.cpu_tdp_watts is not None:
        watts += hardware.cpu_tdp_watts
        found_source = True

    if include_gpu and hardware.gpu_power_limit_watts is not None:
        watts += hardware.gpu_power_limit_watts * hardware.gpu_count
        found_source = True

    if not found_source:
        raise ValueError(
            "No hay ninguna fuente de potencia disponible en este "
            "HardwareProfile (ni cpu_tdp_watts ni gpu_power_limit_watts). "
            "Pasa cpu_tdp_watts manualmente a detect_hardware() si lo "
            "conoces de la hoja de datos, o instala pynvml si hay una GPU "
            "NVIDIA disponible."
        )

    return watts * duration_seconds
