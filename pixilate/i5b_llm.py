"""
I5b: ¿la elección de JIC cambia con el dispositivo? Mismo LLM en GPU y en CPU.

Suma el paquete del CPU (`i5b_cpu.py`, muestreador en Windows) a la energía de
GPU de I5, y agrega candidatos que corren en el CPU (fp32 y bf16). Los pesos
son los de I5: la ejecución en otro dispositivo es un candidato más (línea 16).

Subcomandos (WSL de Pixilate, con el muestreador corriendo en Windows):
    riesgo    r̂ en fp32 de base y LoRA (en GPU), más un chequeo de que el CPU da lo mismo
    energia   e_inf por token con GPU + CPU: candidatos de I5 en GPU y los de CPU
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i5_llm as i5  # noqa: E402  (también fija USE_HUB_KERNELS y el corte de EO)
from i5b_cpu import cpu_joules  # noqa: E402
from jic import measure_gpu_energy, torch_gpu_warmup  # noqa: E402
from jic.energy import _synchronize  # noqa: E402

SALIDA = Path("pixilate/resultados/i5b")
DTYPE = {"fp32": torch.float32, "bf16": torch.bfloat16}


def cargar(modelo: str, dtype: str, device: str, adaptador: str | None = None):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(i5.MODELOS[modelo], dtype=DTYPE[dtype], attn_implementation="sdpa",
                                             device_map=device)  # directo al dispositivo: el WSL tiene poca RAM libre
    if adaptador:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, i5.TRABAJO / adaptador).merge_and_unload()
    return m.to(device).eval()


# ---------------------------------------------------------------------------
# Riesgo en fp32


def riesgo(args) -> None:
    """El CPU corre en fp32 (el Zen 3 no tiene bf16 nativo): su r̂ es el de fp32, calculado en GPU."""
    torch.cuda.set_per_process_memory_fraction(i5.TOPE_VRAM)
    t = i5.textos()
    cortes = {"val": list(t.val[:args.n_eval]), "test": i5.muestra_prueba(t)[:args.n_eval]}
    filas = []
    for modelo in args.modelos:
        tok = i5.tokenizador(modelo)
        for adapt in [None] + [f"{modelo}-lora{n}" for n in (1000, 8000)]:
            m = cargar(modelo, "fp32", "cuda", adapt)
            nombre = f"{modelo}-{(adapt or 'base').split('-')[-1]}-fp32"
            for corte, resenas in cortes.items():
                s, n = i5.nll_por_resena(m, tok, resenas, lote=2)
                print(f"{nombre:18} {corte:4} r̂ {s.sum() / n.sum():.4f} nats/token", flush=True)
                filas += [{"candidato": nombre, "modelo": modelo, "adaptacion": (adapt or "base").split("-")[-1],
                           "cuant": "fp32", "corte": corte, "resena": i, "nll": float(a), "tokens": int(b)}
                          for i, (a, b) in enumerate(zip(s, n))]
            if adapt is None and modelo == args.modelos[0]:
                # Chequeo: la misma red en CPU da el mismo nll por reseña (salvo orden de suma).
                s_gpu, _ = i5.nll_por_resena(m, tok, cortes["val"][:args.n_chequeo], lote=2)
                mc = cargar(modelo, "fp32", "cpu")
                s_cpu, n_cpu = i5.nll_por_resena(mc, tok, cortes["val"][:args.n_chequeo], lote=2, device="cpu")
                dif = np.abs(s_cpu - s_gpu) / n_cpu
                print(f"chequeo CPU contra GPU en fp32 ({args.n_chequeo} reseñas): "
                      f"|Δ| máx {dif.max():.2e}, medio {dif.mean():.2e} nats/token", flush=True)
                del mc
            del m
            torch.cuda.empty_cache()
    i5.escribir(SALIDA / "riesgo_fp32.csv", filas)


# ---------------------------------------------------------------------------
# Energía con GPU + CPU


def medir(f, min_seconds: float, warmup) -> dict:
    """Como `measure_repeated`, pero la misma ventana también lee el paquete del CPU."""
    if warmup is not None:
        warmup()
    runs = 0
    c0 = cpu_joules()
    with measure_gpu_energy() as g:
        inicio = time.perf_counter()
        while runs == 0 or time.perf_counter() - inicio < min_seconds:
            f()
            _synchronize()
            runs += 1
    c1 = cpu_joules()
    r = g.result
    return {"runs": runs, "seconds": r.seconds / runs, "joules_gpu": r.joules / runs,
            "joules_cpu": (c1.joules - c0.joules) / runs, "seconds_cpu": (c1.t - c0.t) / runs,
            "watts_gpu": r.mean_watts, "watts_cpu": (c1.joules - c0.joules) / (c1.t - c0.t),
            "edad_ms": 1e3 * max(c0.edad, c1.edad)}


def reposo(segundos: float) -> tuple[float, float]:
    """P_idle de GPU y de paquete del CPU en la misma ventana."""
    c0 = cpu_joules()
    with measure_gpu_energy() as g:
        time.sleep(segundos)
    c1 = cpu_joules()
    return g.result.mean_watts, (c1.joules - c0.joules) / (c1.t - c0.t)


def energia(args) -> None:
    torch.cuda.set_per_process_memory_fraction(i5.TOPE_VRAM)
    torch.set_num_threads(os.cpu_count())
    t = i5.textos()
    time.sleep(30)  # que la GPU se asiente tras cargar (I2)
    ini = reposo(args.idle_seconds)
    print(f"P_idle inicial: GPU {ini[0]:.2f} W, CPU {ini[1]:.2f} W; {torch.get_num_threads()} hilos", flush=True)
    variantes = [("cuda", md, c) for md in args.modelos_gpu for c in i5.CUANT]
    variantes += [("cpu", md, c) for md, c in (v.split(":") for v in args.cpu)]
    filas = []
    for device, modelo, cuant in variantes:
        tok = i5.tokenizador(modelo)
        m = i5.cargar(modelo, cuant, None) if device == "cuda" else cargar(modelo, cuant, "cpu")
        ts = i5.tareas(m, tok, t, device)
        regs = [r for r in ts if r in args.regimenes]
        warm = torch_gpu_warmup if device == "cuda" else None
        for rep in range(args.reps):
            for reg in regs[rep % len(regs):] + regs[: rep % len(regs)]:
                f, n_tok = ts[reg]
                w = warm or f  # en CPU se calienta con la misma tarea
                filas.append({"dispositivo": "gpu" if device == "cuda" else "cpu", "modelo": modelo, "cuant": cuant,
                              "regimen": reg, "rep": rep, "tokens": n_tok, **medir(f, args.min_seconds, w)})
        ult = {r["regimen"]: r for r in filas[-len(regs):]}
        print(f"{device} {modelo} {cuant}: " + "  ".join(
            f"{k} GPU {1e3 * r['joules_gpu'] / r['tokens']:.2f} + CPU {1e3 * r['joules_cpu'] / r['tokens']:.2f} mJ/token"
            for k, r in ult.items()), flush=True)
        del m, ts
        if device == "cuda":
            torch.cuda.empty_cache()
    fin = reposo(args.idle_seconds)
    print(f"P_idle final: GPU {fin[0]:.2f} W, CPU {fin[1]:.2f} W")
    pg, pc = (ini[0] + fin[0]) / 2, (ini[1] + fin[1]) / 2
    for f in filas:
        f.update(p_idle_gpu_start=ini[0], p_idle_gpu_end=fin[0], p_idle_cpu_start=ini[1], p_idle_cpu_end=fin[1],
                 dynamic_gpu=f["joules_gpu"] - pg * f["seconds"], dynamic_cpu=f["joules_cpu"] - pc * f["seconds_cpu"])
    i5.escribir(SALIDA / f"energia_{datetime.now():%Y%m%d_%H%M}.csv", filas)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("riesgo")
    r.add_argument("--modelos", nargs="+", default=list(i5.MODELOS))
    r.add_argument("--n-eval", type=int, default=i5.N_EVAL)
    r.add_argument("--n-chequeo", type=int, default=16)
    e = sub.add_parser("energia")
    e.add_argument("--modelos-gpu", nargs="*", default=list(i5.MODELOS))
    # 1.5b:fp32 en CPU pide ~6 GB y el WSL de Pixilate tiene ~3 GB libres con los servicios hosteados.
    e.add_argument("--cpu", nargs="*", default=["0.5b:fp32", "0.5b:bf16"], help="modelo:dtype en CPU")
    e.add_argument("--regimenes", nargs="+", default=["prefill", "decod1", "decod16"])
    e.add_argument("--reps", type=int, default=5)
    e.add_argument("--min-seconds", type=float, default=3.0)
    e.add_argument("--idle-seconds", type=float, default=20.0)
    args = p.parse_args()
    t0 = time.perf_counter()
    {"riesgo": riesgo, "energia": energia}[args.cmd](args)
    print(f"Duración: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
