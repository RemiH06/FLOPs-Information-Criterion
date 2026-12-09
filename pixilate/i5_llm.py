"""
I5: JIC con LLMs chicos. r̂ en nats por token, N_inf en tokens generados.

Candidatos: Qwen2.5 {0.5B, 1.5B} × {base, LoRA con 1k o 8k reseñas} × {bf16, int8, nf4}.
La tarea es modelado de lenguaje sobre las reseñas de IMDb del corte de EO (20k/5k
del train oficial, semilla 0): r̂ es la entropía cruzada media por token de
validación, que es la longitud de código precuencial de I3 (sin el factor 2).
Los dos tamaños comparten tokenizador, así que "por token" es la misma unidad.

E_train es la energía del ajuste LoRA; el preentrenamiento es costo hundido para
quien elige (no cambia con la decisión). Cuantizar con bitsandbytes ocurre al
cargar y no se cobra. LoRA se fusiona en los pesos antes de cuantizar: misma
arquitectura que la base, así que e_inf se mide solo sobre la base.

Subcomandos (en WSL de Pixilate, `~/venvs/jic/bin/python`):
    ajustar   LoRA de un tamaño con n reseñas; guarda el adaptador y E_train
    riesgo    nll por reseña (validación y prueba) de cada candidato
    energia   e_inf por token: prefill y decodificación (lote 1 y 16)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Sin kernels del Hub (liger por Triton): se mide PyTorch puro, igual en todos los candidatos.
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # menos fragmentación al tope

from jic import count_torch_bytes, count_torch_flops, idle_power, measure_gpu_energy, measure_repeated, torch_gpu_warmup

EO = Path("/mnt/c/Users/Pixilate2/Desktop/Personal/EO-Proyecto")
sys.path.insert(0, str(EO))
from src import datos  # noqa: E402  (corte de IMDb de EO, no se duplica)

MODELOS = {"0.5b": "Qwen/Qwen2.5-0.5B", "1.5b": "Qwen/Qwen2.5-1.5B"}
CUANT = ("bf16", "int8", "nf4")
TRABAJO = Path.home() / "jic-i5"
SALIDA = Path("pixilate/resultados/i5")
SEMILLA = 0
MAX_LEN = 256
N_EVAL = 500           # reseñas de validación y de prueba para r̂
PROMPT, NUEVOS = 32, 64  # decodificación: 32 tokens de entrada, 64 generados
TOPE_VRAM = 0.6        # ~7 GB de 12: Pixilate también es para jugar


def textos():
    return datos.cargar_imdb(EO / "datos" / "imdb")


def tokenizador(modelo: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODELOS[modelo])
    tok.pad_token = tok.pad_token or tok.eos_token
    return tok


def lote_tokens(tok, textos_: list[str], device: str = "cuda") -> dict[str, torch.Tensor]:
    return tok(textos_, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(device)


def cargar(modelo: str, cuant: str, adaptador: str | None, atn: str = "sdpa"):
    """Base o base + LoRA fusionado, cuantizado después de fusionar."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    fuente = MODELOS[modelo]
    tmp = None
    if adaptador:
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(fuente, dtype=torch.bfloat16)
        fusionado = PeftModel.from_pretrained(base, TRABAJO / adaptador).merge_and_unload()
        tmp = TRABAJO / "tmp-fusionado"
        fusionado.save_pretrained(tmp)
        del base, fusionado
        fuente = str(tmp)
    q = {
        "bf16": None,
        "int8": BitsAndBytesConfig(load_in_8bit=True),
        "nf4": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16),
    }[cuant]
    m = AutoModelForCausalLM.from_pretrained(
        fuente, dtype=torch.bfloat16, quantization_config=q, attn_implementation=atn, device_map="cuda"
    ).eval()
    if tmp:
        shutil.rmtree(tmp)
    return m


# ---------------------------------------------------------------------------
# Ajuste LoRA


def ajustar(args) -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.cuda.set_per_process_memory_fraction(TOPE_VRAM)
    torch.manual_seed(SEMILLA)
    tok = tokenizador(args.modelo)
    t = textos()
    resenas = list(t.train[: args.n])
    m = AutoModelForCausalLM.from_pretrained(MODELOS[args.modelo], dtype=torch.bfloat16, device_map="cuda")
    m.gradient_checkpointing_enable()
    m.enable_input_require_grads()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    m = get_peft_model(m, cfg)
    for p in m.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # adaptador en fp32, cómputo en bf16
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=args.lr)
    pasos = (len(resenas) + args.lote - 1) // args.lote
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=pasos, pct_start=0.05)
    orden = np.random.default_rng(SEMILLA).permutation(len(resenas))
    m.train()
    tokens_vistos = 0
    micro = args.lote
    reposo = idle_power(args.idle_seconds)
    with measure_gpu_energy() as med:
        for k in range(pasos):
            X = lote_tokens(tok, [resenas[i] for i in orden[k * args.lote:(k + 1) * args.lote]])
            while True:
                try:
                    perdida = paso_en_trozos(m, X, micro)
                    break
                except torch.OutOfMemoryError:
                    # Regla de Pixilate: ante un OOM se reintenta con micro-lotes más chicos, no se muere.
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if micro == 1:
                        raise
                    micro //= 2
                    print(f"  OOM en el paso {k}: micro-lote {micro}", flush=True)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tokens_vistos += int(X["attention_mask"].sum())
            if k % 50 == 0:
                print(f"  paso {k}/{pasos}  pérdida {perdida.item():.3f}", flush=True)
    r = med.result
    nombre = f"{args.modelo}-lora{args.n}"
    m.save_pretrained(TRABAJO / nombre)
    print(f"{nombre}: E_train {r.joules:.0f} J en {r.seconds:.0f} s ({r.mean_watts:.0f} W), {tokens_vistos} tokens")
    escribir(SALIDA / f"ajuste_{nombre}.csv", [{
        "modelo": args.modelo, "n_resenas": args.n, "tokens": tokens_vistos, "joules": r.joules,
        "seconds": r.seconds, "watts": r.mean_watts, "method": r.method, "p_idle": reposo.mean_watts,
        "dynamic_joules": r.joules - reposo.mean_watts * r.seconds,
    }])


def paso_en_trozos(m, X, micro: int) -> torch.Tensor:
    """Gradiente del lote completo en micro-lotes; cada pérdida pesa por sus tokens (= la media del lote)."""
    n_tot = int(X["attention_mask"][:, 1:].sum())
    total = 0.0
    for i in range(0, X["input_ids"].shape[0], micro):
        x = {k: v[i:i + micro] for k, v in X.items()}
        etiquetas = x["input_ids"].masked_fill(x["attention_mask"] == 0, -100)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            perdida = m(**x, labels=etiquetas).loss * (int(x["attention_mask"][:, 1:].sum()) / n_tot)
        perdida.backward()
        total += perdida.detach()
    return total


# ---------------------------------------------------------------------------
# Riesgo


@torch.inference_mode()
def nll_por_resena(m, tok, resenas: list[str], lote: int = 4, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Suma de -log p de cada token (sin el primero) y cuántos tokens tuvo cada reseña."""
    sumas, cuentas = [], []
    for i in range(0, len(resenas), lote):
        X = lote_tokens(tok, resenas[i:i + lote], device)
        z = m(**X).logits[:, :-1].float()
        y = X["input_ids"][:, 1:]
        mask = X["attention_mask"][:, 1:].bool()
        nll = torch.nn.functional.cross_entropy(z.transpose(1, 2), y, reduction="none")
        sumas.append((nll * mask).sum(1).cpu().numpy())
        cuentas.append(mask.sum(1).cpu().numpy())
    return np.concatenate(sumas), np.concatenate(cuentas)


def muestra_prueba(t) -> list[str]:
    """El test de IMDb viene ordenado por etiqueta: se baraja con semilla fija."""
    idx = np.random.default_rng(SEMILLA).permutation(len(t.test))[:N_EVAL]
    return [t.test[i] for i in idx]


def riesgo(args) -> None:
    torch.cuda.set_per_process_memory_fraction(TOPE_VRAM)
    t = textos()
    cortes = {"val": list(t.val[:args.n_eval]), "test": muestra_prueba(t)[:args.n_eval]}
    filas = []
    for modelo in args.modelos:
        tok = tokenizador(modelo)
        adaptadores = [None] + [f"{modelo}-lora{n}" for n in (1000, 8000) if (TRABAJO / f"{modelo}-lora{n}").exists()]
        for adapt, cuant in itertools.product(adaptadores, CUANT):
            m = cargar(modelo, cuant, adapt)
            nombre = f"{modelo}-{(adapt or 'base').split('-')[-1]}-{cuant}"
            for corte, resenas in cortes.items():
                s, n = nll_por_resena(m, tok, resenas)
                print(f"{nombre:18} {corte:4} r̂ {s.sum() / n.sum():.4f} nats/token", flush=True)
                filas += [{"candidato": nombre, "modelo": modelo, "adaptacion": (adapt or "base").split("-")[-1],
                           "cuant": cuant, "corte": corte, "resena": i, "nll": float(a), "tokens": int(b)}
                          for i, (a, b) in enumerate(zip(s, n))]
            del m
            torch.cuda.empty_cache()
    escribir(SALIDA / "riesgo.csv", filas)


# ---------------------------------------------------------------------------
# Energía por token


def tareas(m, tok, t, device: str = "cuda") -> dict[str, tuple]:
    """Régimen → (función, tokens que cuenta). Prefill sin logits por posición, como en servicio."""
    largas = [r for r in t.val[N_EVAL:N_EVAL + 200] if len(tok(r)["input_ids"]) >= MAX_LEN]
    Xp = lote_tokens(tok, largas[:8], device)
    ids = tok(largas[:16], truncation=True, max_length=PROMPT, return_tensors="pt").to(device)

    @torch.inference_mode()
    def prefill():
        return m(**Xp, logits_to_keep=1, use_cache=False).logits

    def decod(b):
        @torch.inference_mode()
        def f():
            return m.generate(input_ids=ids["input_ids"][:b], attention_mask=ids["attention_mask"][:b],
                              max_new_tokens=NUEVOS, min_new_tokens=NUEVOS, do_sample=False,
                              pad_token_id=tok.pad_token_id)
        return f

    return {"prefill": (prefill, 8 * MAX_LEN), "decod1": (decod(1), NUEVOS), "decod16": (decod(16), 16 * NUEVOS)}


def energia(args) -> None:
    torch.cuda.set_per_process_memory_fraction(TOPE_VRAM)
    t = textos()
    time.sleep(30)  # el reposo recién cargado sale alto (I2): primero se deja asentar la GPU
    reposo_ini = idle_power(args.idle_seconds)
    print(f"P_idle inicial: {reposo_ini.mean_watts:.2f} W", flush=True)
    filas = []
    variantes = [(md, c, "sdpa") for md in args.modelos for c in CUANT] + [(md, "bf16", "eager") for md in args.modelos]
    for modelo, cuant, atn in variantes:
        tok = tokenizador(modelo)
        m = cargar(modelo, cuant, None, atn)
        ts = tareas(m, tok, t)
        conteos = {}
        for reg, (f, _) in ts.items():
            # FlopCounterMode no acepta sdpa con GQA (grupos de cabezas de K/V): los FLOPs se cuentan
            # con eager, que hace la misma aritmética; los bytes, con la atención real.
            m.set_attn_implementation("eager")
            fl = count_torch_flops(f).total
            m.set_attn_implementation(atn)
            by = count_torch_bytes(f) if cuant == "bf16" else None
            conteos[reg] = (fl, by.total if by else None, by.operations if by else None)
        for rep in range(args.reps):
            regs = list(ts)
            for reg in regs[rep % 3:] + regs[: rep % 3]:
                f, n_tok = ts[reg]
                med, _ = measure_repeated(f, args.min_seconds, warmup=torch_gpu_warmup)
                fl, by, ops = conteos[reg]
                filas.append({
                    "modelo": modelo, "cuant": cuant, "atencion": atn, "regimen": reg, "rep": rep,
                    "tokens": n_tok, "flops": fl, "bytes": by, "ops": ops, "joules": med.joules,
                    "seconds": med.seconds, "runs": med.runs, "watts": med.window.mean_watts, "method": med.method,
                })
        e = {r["regimen"]: r["joules"] / r["tokens"] for r in filas[-3:]}
        print(f"{modelo} {cuant} {atn}: " + "  ".join(f"{k} {1e3 * v:.2f} mJ/token" for k, v in e.items()), flush=True)
        del m
        torch.cuda.empty_cache()
    reposo_fin = idle_power(args.idle_seconds)
    p_idle = (reposo_ini.mean_watts + reposo_fin.mean_watts) / 2
    print(f"P_idle final: {reposo_fin.mean_watts:.2f} W")
    for f in filas:
        f.update(p_idle_start=reposo_ini.mean_watts, p_idle_end=reposo_fin.mean_watts,
                 dynamic_joules=f["joules"] - p_idle * f["seconds"])
    escribir(SALIDA / f"energia_{datetime.now():%Y%m%d_%H%M}.csv", filas)


def escribir(ruta: Path, filas: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"Guardado: {ruta}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ajustar")
    a.add_argument("--modelo", choices=list(MODELOS), required=True)
    a.add_argument("--n", type=int, required=True)
    a.add_argument("--lote", type=int, default=8)
    a.add_argument("--lr", type=float, default=2e-4)
    a.add_argument("--idle-seconds", type=float, default=10.0)
    r = sub.add_parser("riesgo")
    r.add_argument("--modelos", nargs="+", default=list(MODELOS))
    r.add_argument("--n-eval", type=int, default=N_EVAL)
    e = sub.add_parser("energia")
    e.add_argument("--modelos", nargs="+", default=list(MODELOS))
    e.add_argument("--reps", type=int, default=5)
    e.add_argument("--min-seconds", type=float, default=2.0)
    e.add_argument("--idle-seconds", type=float, default=20.0)
    args = p.parse_args()
    t0 = time.perf_counter()
    {"ajustar": ajustar, "riesgo": riesgo, "energia": energia}[args.cmd](args)
    print(f"Duración: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
