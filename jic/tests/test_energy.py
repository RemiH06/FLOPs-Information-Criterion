"""El medidor de energía con un NVML simulado: GPU a potencia constante."""

import time

import pytest

from jic import energy


class FakeNVML:
    class NVMLError(Exception):
        pass

    class NVMLError_NotSupported(NVMLError):
        pass

    def __init__(self, watts: float, counter_supported: bool):
        self.watts = watts
        self.counter_supported = counter_supported
        self.t0 = time.perf_counter()
        self.initialized = 0

    def nvmlInit(self):
        self.initialized += 1

    def nvmlShutdown(self):
        self.initialized -= 1

    def nvmlDeviceGetHandleByIndex(self, index):
        return index

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        if not self.counter_supported:
            raise self.NVMLError_NotSupported()
        return int((time.perf_counter() - self.t0) * self.watts * 1000)  # mJ

    def nvmlDeviceGetPowerUsage(self, handle):
        return int(self.watts * 1000)  # mW


@pytest.fixture
def fake(monkeypatch):
    def install(**kw):
        nvml = FakeNVML(**kw)
        monkeypatch.setattr(energy, "_load_nvml", lambda: nvml)
        return nvml

    return install


@pytest.mark.parametrize("supported, method", [(True, "counter"), (False, "power_sampling")])
def test_constant_power_gives_watts_times_seconds(fake, supported, method):
    nvml = fake(watts=120.0, counter_supported=supported)
    with energy.measure_gpu_energy(sample_hz=50) as m:
        time.sleep(0.3)
    r = m.result
    assert r.method == method
    assert r.seconds >= 0.3
    assert r.joules == pytest.approx(120.0 * r.seconds, rel=0.05)
    assert r.mean_watts == pytest.approx(120.0, rel=0.05)
    assert nvml.initialized == 0  # siempre cierra NVML


def test_sampling_reports_samples(fake):
    fake(watts=50.0, counter_supported=False)
    with energy.measure_gpu_energy(sample_hz=100) as m:
        time.sleep(0.2)
    assert m.result.n_samples >= 10


def test_result_unavailable_inside_block(fake):
    fake(watts=50.0, counter_supported=True)
    with energy.measure_gpu_energy() as m:
        with pytest.raises(RuntimeError):
            m.result


def test_exception_in_block_still_shuts_down(fake):
    nvml = fake(watts=50.0, counter_supported=False)
    with pytest.raises(ZeroDivisionError):
        with energy.measure_gpu_energy():
            1 / 0
    assert nvml.initialized == 0


def test_idle_power_and_dynamic_joules(fake):
    fake(watts=20.0, counter_supported=True)
    idle = energy.idle_power(0.2)
    assert idle.mean_watts == pytest.approx(20.0, rel=0.05)
    run = energy.EnergyMeasurement(joules=1000.0, seconds=10.0, method="counter", device_index=0)
    assert energy.dynamic_joules(run, idle_watts=20.0) == 800.0
