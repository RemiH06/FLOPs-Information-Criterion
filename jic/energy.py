"""
Medición de energía de GPU con NVML (extra "energy").

Método preferido: el contador acumulado `nvmlDeviceGetTotalEnergyConsumption`
(mJ desde que cargó el driver; Volta en adelante). La energía de una ventana es
la resta de dos lecturas: no hay muestreo ni integración que meta error.

Respaldo: si el driver lanza NotSupported, un hilo muestrea
`nvmlDeviceGetPowerUsage` (mW) a `sample_hz` y se integra por trapecio. Es más
ruidoso y pierde picos más cortos que el periodo; por eso el resultado dice qué
método se usó.

Solo mide la GPU: en Windows no hay RAPL para CPU y DRAM.
"""

from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterator, Literal, Optional, TypeVar

Method = Literal["counter", "power_sampling"]
T = TypeVar("T")


@dataclass(frozen=True)
class EnergyMeasurement:
    joules: float
    seconds: float
    method: Method
    device_index: int
    n_samples: int = 0  # solo con power_sampling

    @property
    def mean_watts(self) -> float:
        return self.joules / self.seconds if self.seconds > 0 else 0.0


class EnergyMeter:
    """Lo que entrega `measure_gpu_energy`. `result` existe al salir del bloque."""

    def __init__(self) -> None:
        self._result: Optional[EnergyMeasurement] = None

    @property
    def result(self) -> EnergyMeasurement:
        if self._result is None:
            raise RuntimeError("La medición termina al salir del bloque `with`.")
        return self._result


def _load_nvml():
    import pynvml

    return pynvml


def _synchronize() -> None:
    # Solo si el código medido ya usa torch: importarlo aquí costaría segundos.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def _trapezoid_joules(samples: list[tuple[float, float]]) -> float:
    return sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in zip(samples, samples[1:]))


def _sample_power(nvml, handle, period: float, stop: threading.Event, out: list) -> None:
    while not stop.wait(period):
        out.append((time.perf_counter(), nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0))


@contextmanager
def measure_gpu_energy(device_index: int = 0, sample_hz: float = 10.0) -> Iterator[EnergyMeter]:
    """
    Mide los Joules de la GPU durante el bloque:

        with measure_gpu_energy() as m:
            entrenar()
        m.result.joules, m.result.method, m.result.seconds

    Sincroniza CUDA en ambos extremos para que el trabajo encolado caiga
    dentro de la ventana.
    """
    nvml = _load_nvml()
    nvml.nvmlInit()
    meter = EnergyMeter()
    try:
        handle = nvml.nvmlDeviceGetHandleByIndex(device_index)
        try:
            start_mj = nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            method: Method = "counter"
        except nvml.NVMLError_NotSupported:
            method = "power_sampling"

        _synchronize()
        if method == "counter":
            start_mj = nvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            t0 = time.perf_counter()
            yield meter
            _synchronize()
            seconds = time.perf_counter() - t0
            joules = (nvml.nvmlDeviceGetTotalEnergyConsumption(handle) - start_mj) / 1000.0
            meter._result = EnergyMeasurement(joules, seconds, method, device_index)
            return

        samples = [(time.perf_counter(), nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)]
        stop = threading.Event()
        sampler = threading.Thread(
            target=_sample_power, args=(nvml, handle, 1.0 / sample_hz, stop, samples), daemon=True
        )
        sampler.start()
        try:
            yield meter
            _synchronize()
        finally:
            stop.set()
            sampler.join()
        samples.append((time.perf_counter(), nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0))
        meter._result = EnergyMeasurement(
            joules=_trapezoid_joules(samples),
            seconds=samples[-1][0] - samples[0][0],
            method=method,
            device_index=device_index,
            n_samples=len(samples),
        )
    finally:
        nvml.nvmlShutdown()


@dataclass(frozen=True)
class RepeatedMeasurement:
    """Energía y tiempo por ejecución, promediados sobre `runs` dentro de una ventana."""

    joules: float
    seconds: float
    runs: int
    window: EnergyMeasurement

    @property
    def method(self) -> Method:
        return self.window.method


def torch_gpu_warmup(seconds: float = 0.5, n: int = 2048) -> None:
    """Matmuls en la GPU para que el reloj llegue al mismo estado antes de medir."""
    import torch

    a = torch.randn(n, n, device="cuda")
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        a = torch.tanh(a @ a)
        torch.cuda.synchronize()


def measure_repeated(
    task: Callable[[], T],
    min_seconds: float = 2.0,
    *,
    warmup: Optional[Callable[[], None]] = None,
    device_index: int = 0,
    sample_hz: float = 10.0,
) -> tuple[RepeatedMeasurement, T]:
    """
    Repite `task` dentro de una sola ventana hasta juntar `min_seconds` y divide
    entre las repeticiones. Regresa la medición y la salida de la última.

    Por qué: el contador de NVML se actualiza cada ~100 ms, así que una ventana
    de una tarea corta es casi puro error de cuantización. En el proyecto de
    EO, con ventanas de 2 s y `warmup=torch_gpu_warmup` (0.5 s antes de cada
    ventana), el CV de E_train bajó a 2-12 %; sin calentar, la misma logística
    iba de 3.7 a 13 J según el estado de reloj de la GPU.
    """
    if min_seconds < 0:
        raise ValueError(f"min_seconds debe ser >= 0, se recibió {min_seconds}.")
    if warmup is not None:
        warmup()
    runs, output = 0, None
    with measure_gpu_energy(device_index, sample_hz) as meter:
        start = time.perf_counter()
        while runs == 0 or time.perf_counter() - start < min_seconds:
            output = task()
            _synchronize()
            runs += 1
    window = meter.result
    return RepeatedMeasurement(window.joules / runs, window.seconds / runs, runs, window), output


def idle_power(seconds: float = 30.0, device_index: int = 0) -> EnergyMeasurement:
    """Mide la GPU en reposo `seconds` segundos. P_idle es `.mean_watts`."""
    if seconds <= 0:
        raise ValueError(f"seconds debe ser > 0, se recibió {seconds}.")
    with measure_gpu_energy(device_index) as meter:
        time.sleep(seconds)
    return meter.result


def dynamic_joules(measurement: EnergyMeasurement, idle_watts: float) -> float:
    """Energía por encima del reposo: total − P_idle·t."""
    return measurement.joules - idle_watts * measurement.seconds
