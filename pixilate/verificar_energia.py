"""Verifica el medidor de JIC en la GPU real: reposo, carga con matmuls y FLOPs."""
import time
import pynvml
import torch
from jic import count_torch_flops, dynamic_joules, idle_power, measure_gpu_energy

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
print("GPU:", pynvml.nvmlDeviceGetName(h), "driver", pynvml.nvmlSystemGetDriverVersion())
try:
    print("contador acumulado (mJ):", pynvml.nvmlDeviceGetTotalEnergyConsumption(h))
except pynvml.NVMLError as e:
    print("contador acumulado: error", type(e).__name__, e)
pynvml.nvmlShutdown()

idle = idle_power(10)
print(f"reposo: {idle.method}, {idle.seconds:.2f} s, {idle.joules:.1f} J, {idle.mean_watts:.1f} W")

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")
flops_per = count_torch_flops(torch.matmul, a, b).total
torch.cuda.synchronize()
iters = 0
with measure_gpu_energy() as m:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 5:
        for _ in range(20):
            a @ b
        torch.cuda.synchronize()
        iters += 20
r = m.result
print(f"carga: {r.method}, {r.seconds:.2f} s, {r.joules:.1f} J, {r.mean_watts:.1f} W, "
      f"dinamica {dynamic_joules(r, idle.mean_watts):.1f} J")
total_flops = flops_per * iters
print(f"FLOPs: {total_flops:.3e} ({total_flops / r.seconds / 1e12:.2f} TFLOP/s), "
      f"{total_flops / r.joules / 1e9:.1f} GFLOP/J")
