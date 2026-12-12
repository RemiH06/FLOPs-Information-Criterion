"""
I6 (b): e_inf por token de las arquitecturas de I6, con MHA y con GQA, en el WSL de Pixilate.

    python pixilate/i6_inferencia.py [--reps 3] [--min-seconds 3] [--solo NOMBRE...]

Variantes: una corrida por arquitectura (capas, d, kv) de los planes a, gqa y d de `i6_llm.py`, la de
más tokens con pesos (e_inf no depende de D).

Regímenes, en bf16 con sdpa (prompts tomados de val.bin):
    prefill        8 × 256 tokens, sin caché, solo el logit final (como en servicio)
    pre{P}x{b}     prefill de b prompts de P tokens con caché: lo que `gen` paga antes de decodificar
    gen{P}x{b}     generate de 64 tokens nuevos tras b prompts de P tokens; cuenta los b·64 nuevos
Decodificación pura = gen − pre del mismo (P, b). La caché de K/V solo pesa con P y b grandes
(d512 MHA con 1024 posiciones y lote 64: ~1 GB contra 50 MB de pesos); ahí se prueba la hipótesis
de que GQA casi no mueve FLOPs pero sí la energía de decodificar.

FLOPs con eager (FlopCounterMode no acepta sdpa con GQA); bytes y operaciones con la atención
real (`count_torch_bytes`). Energía de GPU y, si corre el muestreador de I5b, del paquete del CPU.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import i6_llm as i6

i6.sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from jic import count_torch_bytes, count_torch_flops, idle_power, measure_gpu_energy, torch_gpu_warmup

NUEVOS = 64
CTX_MAX = 2048          # RoPE no tiene parámetros: los pesos de ctx 256 corren con posiciones mayores
REGIMENES_GEN = [(32, 1), (32, 16), (32, 64), (960, 16), (960, 64)]


def variantes() -> list[i6.Corrida]:
    """Una corrida por arquitectura (capas, d, kv), la de más tokens con pesos: e_inf no depende de D."""
    todas = i6.plan("a") + i6.plan("gqa") + i6.plan("d")
    con_pesos = [c for c in todas if (i6.TRABAJO / "corridas" / c.nombre / "modelo.pt").exists()] or todas
    mejor = {}
    for c in sorted(con_pesos, key=lambda c: c.tokens):
        mejor[(c.capas, c.d, c.kv)] = c
    return sorted(mejor.values(), key=lambda c: (c.d, c.capas, -c.kv))


def cargar(c: i6.Corrida, device: str):
    """None si la corrida no tiene pesos (no se entrenó todavía)."""
    pesos = i6.TRABAJO / "corridas" / c.nombre / "modelo.pt"
    if not pesos.exists():
        return None
    m = i6.construir(c, ctx_max=CTX_MAX)
    m.load_state_dict(torch.load(pesos, map_location="cpu"))
    return m.to(device=device, dtype=torch.bfloat16).eval()


def tareas(m, device: str) -> dict[str, tuple]:
    """Régimen → (función, tokens que cuenta)."""
    val = i6.tokens("val")
    rng = np.random.default_rng(i6.SEMILLA)

    def prompts(b: int, p: int) -> torch.Tensor:
        ini = rng.integers(0, len(val) - p, size=b)
        return torch.from_numpy(np.stack([val[i: i + p] for i in ini]).astype(np.int64)).to(device)

    X = prompts(8, i6.CTX)

    @torch.inference_mode()
    def prefill():
        return m(input_ids=X, logits_to_keep=1, use_cache=False).logits

    ts = {"prefill": (prefill, X.numel())}
    for p, b in REGIMENES_GEN:
        ids = prompts(b, p)

        def pre(ids=ids):
            with torch.inference_mode():
                return m(input_ids=ids, logits_to_keep=1, use_cache=True).logits

        def gen(ids=ids):
            with torch.inference_mode():
                return m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=NUEVOS,
                                  min_new_tokens=NUEVOS, do_sample=False, eos_token_id=None, pad_token_id=0)

        if p > 32:  # con P = 32 el prefill es despreciable frente a 64 pasos de decodificación
            ts[f"pre{p}x{b}"] = (pre, b * NUEVOS)  # por token generado, para restarlo directo de gen
        ts[f"gen{p}x{b}"] = (gen, b * NUEVOS)
    return ts


def cpu_lector():
    try:
        from i5b_cpu import cpu_joules

        cpu_joules()
        return cpu_joules
    except Exception as e:
        print(f"sin paquete del CPU ({e})", flush=True)
        return None


def sincronizar(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def medir(f, min_seconds: float, device: str, cpu) -> dict:
    """Ventana única de ≥ min_seconds repitiendo f (protocolo de `measure_repeated`), GPU y paquete."""
    if device == "cuda":
        torch_gpu_warmup()
    f()
    sincronizar(device)
    runs = 0
    c0 = cpu() if cpu else None
    with measure_gpu_energy() as g:
        inicio = time.perf_counter()
        while runs == 0 or time.perf_counter() - inicio < min_seconds:
            f()
            sincronizar(device)
            runs += 1
    c1 = cpu() if cpu else None
    r = g.result
    fila = {"runs": runs, "seconds": r.seconds / runs, "joules_gpu": r.joules / runs, "watts_gpu": r.mean_watts,
            "joules_cpu": None, "watts_cpu": None}
    if c0 is not None:
        fila["joules_cpu"] = (c1.joules - c0.joules) / runs
        fila["watts_cpu"] = (c1.joules - c0.joules) / (c1.t - c0.t)
    return fila


def contar(m, f, device: str) -> tuple[float, float, float, float]:
    """FLOPs (eager), bytes y operaciones (sdpa) y memoria pico en GB de una llamada."""
    if device == "cuda":  # eager con 64 × 960 en L12-d768 pide más que el tope; contar no mide energía
        torch.cuda.set_per_process_memory_fraction(0.95)
    m.set_attn_implementation("eager")
    fl = count_torch_flops(f).total
    m.set_attn_implementation("sdpa")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(i6.TOPE_VRAM)
    by = count_torch_bytes(f)
    pico = 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        f()
        pico = torch.cuda.max_memory_allocated() / 1e9
    return fl, by.total, by.operations, pico


def reposo(segundos: float, cpu) -> tuple[float, float | None]:
    c0 = cpu() if cpu else None
    w = idle_power(segundos).mean_watts
    c1 = cpu() if cpu else None
    return w, ((c1.joules - c0.joules) / (c1.t - c0.t) if c0 is not None else None)


def guardar(ruta: Path, filas: list[dict], ini: tuple, fin: tuple) -> None:
    pg = (ini[0] + fin[0]) / 2
    pc = (ini[1] + fin[1]) / 2 if ini[1] is not None else None
    for f in filas:
        f.update(p_idle_gpu_start=ini[0], p_idle_gpu_end=fin[0], p_idle_cpu_start=ini[1], p_idle_cpu_end=fin[1],
                 dynamic_gpu=f["joules_gpu"] - pg * f["seconds"],
                 dynamic_cpu=(f["joules_cpu"] - pc * f["seconds"]) if pc is not None and f["joules_cpu"] else None)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--idle-seconds", type=float, default=20.0)
    p.add_argument("--solo", nargs="*", default=None, help="nombres de corridas")
    p.add_argument("--regimenes", nargs="*", default=None, help="subconjunto de regímenes (para probar)")
    a = p.parse_args()
    t0 = time.perf_counter()
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(i6.TOPE_VRAM)
    cpu = cpu_lector()
    time.sleep(30 if a.device == "cuda" else 0)  # que la GPU se asiente (I2)
    ini = reposo(a.idle_seconds, cpu)
    print(f"P_idle inicial: GPU {ini[0]:.2f} W, CPU {ini[1]} W", flush=True)
    ruta = i6.SALIDA / f"inferencia_{datetime.now():%Y%m%d_%H%M}.csv"
    parcial = ruta.with_name("parcial_" + ruta.name)  # una falla a medias no pierde lo ya medido
    filas = []
    for c in variantes():
        if a.solo and c.nombre not in a.solo:
            continue
        m = cargar(c, a.device)
        if m is None:
            print(f"{c.nombre}: sin pesos, se salta", flush=True)
            continue
        ts = tareas(m, a.device)
        regs = [r for r in ts if not a.regimenes or r in a.regimenes]
        conteos = {r: contar(m, ts[r][0], a.device) for r in regs}
        for rep in range(a.reps):
            for reg in regs[rep % len(regs):] + regs[: rep % len(regs)]:
                f, n_tok = ts[reg]
                fl, by, ops, pico = conteos[reg]
                filas.append({"corrida": c.nombre, "capas": c.capas, "d": c.d, "cabezas": c.cabezas, "kv": c.kv,
                              "regimen": reg, "rep": rep, "tokens": n_tok, "flops": fl, "bytes": by, "ops": ops,
                              "mem_pico_gb": pico, **medir(f, a.min_seconds, a.device, cpu)})
        ult = {r["regimen"]: r for r in filas[-len(regs):]}
        print(f"{c.nombre}: " + "  ".join(f"{k} {1e3 * r['joules_gpu'] / r['tokens']:.3f}" for k, r in ult.items())
              + " mJ/token de GPU", flush=True)
        guardar(parcial, filas, ini, ini)
        del m, ts
        if a.device == "cuda":
            torch.cuda.empty_cache()
    fin = reposo(a.idle_seconds, cpu)
    print(f"P_idle final: GPU {fin[0]:.2f} W, CPU {fin[1]} W")
    guardar(ruta, filas, ini, fin)
    parcial.unlink(missing_ok=True)
    print(f"Guardado: {ruta}\nDuración: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
