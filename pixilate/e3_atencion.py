"""
E3: ¿los mismos FLOPs dan los mismos Joules? Atención con tres kernels de SDPA.

El mismo `scaled_dot_product_attention` corre con los backends math, flash y
memory-efficient (`torch.nn.attention.sdpa_kernel`). Los tres calculan lo mismo
y, según `FlopCounterMode`, con los mismos FLOPs; lo que cambia es el tráfico a
memoria (math materializa la matriz L×L de atención, los otros dos no).

`manual` es la línea base justa de "atención estándar": matmul, softmax y matmul
en bf16, sin kernel fusionado. El backend math de PyTorch sube los puntajes a
fp32, así que exagera el costo de no fusionar.

Uso (en Pixilate, con el venv del repo):
    python pixilate/e3_atencion.py --solo-flops       # premisa: FLOPs iguales
    python pixilate/e3_atencion.py                    # experimento completo

Protocolo de energía: P_idle de 30 s al inicio y al final; por cada (L, modo)
se miden los tres backends en turno rotado `--reps` veces, cada medición con
`measure_repeated` (ventana de 2 s, calentamiento de 0.5 s). Se reporta energía
total y dinámica (total − P_idle·t). bf16 en los tres: flash no acepta fp32.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from jic import count_torch_flops, idle_power, measure_repeated, torch_gpu_warmup

BACKENDS = {
    "math": SDPBackend.MATH,
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "manual": None,
}
MODES = ("forward", "train")  # train = forward + backward


def make_inputs(batch: int, heads: int, seq: int, dim: int, grad: bool):
    shape = (batch, heads, seq, dim)
    return [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=grad)
        for _ in range(3)
    ]


def manual_attention(q, k, v):
    scores = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    return torch.softmax(scores, dim=-1) @ v


def attention(backend: str, q, k, v):
    if backend == "manual":
        return manual_attention(q, k, v)
    with sdpa_kernel(BACKENDS[backend]):
        return F.scaled_dot_product_attention(q, k, v)


def make_task(backend: str, mode: str, q, k, v):
    if mode == "forward":
        def task():
            with torch.no_grad():
                return attention(backend, q, k, v)
    else:
        grad_out = torch.randn_like(q)

        def task():
            attention(backend, q, k, v).backward(grad_out)
            q.grad = k.grad = v.grad = None
    return task


def peak_bytes(task) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    task()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--solo-flops", action="store_true")
    p.add_argument("--seqs", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--min-seconds", type=float, default=2.0)
    p.add_argument("--idle-seconds", type=float, default=30.0)
    p.add_argument("--out", type=Path, default=Path("pixilate/resultados"))
    args = p.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.6)  # dejar margen en la GPU de juego
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | cuda {torch.version.cuda}")

    rows = []
    idle_start = None if args.solo_flops else idle_power(args.idle_seconds)
    if idle_start:
        print(f"P_idle inicial: {idle_start.mean_watts:.2f} W")

    for seq in args.seqs:
        for mode in MODES:
            q, k, v = make_inputs(args.batch, args.heads, seq, args.dim, mode == "train")
            tasks, info = {}, {}
            for b in args.backends:
                task = make_task(b, mode, q, k, v)
                try:
                    flops = count_torch_flops(task)
                    info[b] = (flops.total, peak_bytes(task))
                    tasks[b] = task
                except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                    print(f"  L={seq} {mode} {b}: no corre ({type(e).__name__}: {str(e)[:80]})")
                    torch.cuda.empty_cache()
            flop_set = {f for f, _ in info.values()}
            print(f"L={seq} {mode}: " + ", ".join(
                f"{b} {f:.3e} FLOPs {m / 2**20:.0f} MiB" for b, (f, m) in info.items()
            ) + ("" if len(flop_set) <= 1 else "  <-- FLOPs DISTINTOS"))
            if args.solo_flops:
                continue

            for rep in range(args.reps):
                order = list(tasks)[rep % len(tasks):] + list(tasks)[: rep % len(tasks)]
                for b in order:
                    m, _ = measure_repeated(tasks[b], args.min_seconds, warmup=torch_gpu_warmup)
                    rows.append({
                        "batch": args.batch, "seq": seq, "mode": mode, "backend": b, "rep": rep,
                        "flops": info[b][0], "peak_bytes": info[b][1],
                        "joules": m.joules, "seconds": m.seconds, "runs": m.runs,
                        "window_joules": m.window.joules, "window_seconds": m.window.seconds,
                        "method": m.method,
                    })
            del q, k, v, tasks
            torch.cuda.empty_cache()

    if args.solo_flops:
        return
    idle_end = idle_power(args.idle_seconds)
    p_idle = (idle_start.mean_watts + idle_end.mean_watts) / 2
    print(f"P_idle final: {idle_end.mean_watts:.2f} W; se usa el promedio {p_idle:.2f} W")
    for r in rows:
        r["p_idle_start"] = idle_start.mean_watts
        r["p_idle_end"] = idle_end.mean_watts
        r["dynamic_joules"] = r["joules"] - p_idle * r["seconds"]

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"e3_{datetime.now():%Y%m%d_%H%M}_b{args.batch}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Guardado: {path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"Duración: {time.perf_counter() - t0:.0f} s")
