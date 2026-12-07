"""measure_repeated en la GPU real: una tarea corta (~10 ms) medida 5 veces, con y sin calentar."""
import statistics

import torch
from jic import measure_repeated, torch_gpu_warmup

a = torch.randn(2048, 2048, device="cuda")


def tarea():
    for _ in range(10):
        a @ a


for nombre, warmup in (("sin calentar", None), ("con calentar", torch_gpu_warmup)):
    js = []
    for _ in range(5):
        r, _ = measure_repeated(tarea, min_seconds=2.0, warmup=warmup)
        js.append(r.joules)
    cv = statistics.stdev(js) / statistics.mean(js)
    print(f"{nombre}: {r.method}, {r.runs} repeticiones, {statistics.mean(js):.3f} J por ejecucion, CV {cv:.1%}")
