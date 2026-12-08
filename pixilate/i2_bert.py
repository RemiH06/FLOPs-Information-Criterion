"""
I2: el mismo bert-mini corrido de varias formas, cada forma un candidato de JIC.

Los pesos son los mismos en todas las configuraciones; cambian la precisión
(fp32, bf16, fp16), la atención (eager, sdpa), el lote y el tope de potencia
de la GPU. La precisión y la atención mueven r̂ (poco) y e_inf; el lote y el
tope solo mueven e_inf.

Subcomandos (en WSL de Pixilate, `~/venvs/jic/bin/python`):
    entrenar   ajusta bert-mini con el mejor trial de EO (#15) y guarda los pesos
    riesgo     r̂ y accuracy de validación por (precisión, atención)
    energia    e_inf por (precisión, atención, lote) con el tope de potencia vigente
    perfil     una sola pasada de una configuración entre cudaProfilerStart/Stop (para ncu)

El tope de potencia lo pone `i2_topes.ps1` desde Windows (pide administrador);
aquí solo se lee y se anota.

Datos y código del modelo vienen del proyecto de EO (mismo corte de IMDb:
20k/5k de train oficial, semilla 0), para que r̂ sea comparable con el suyo.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from jic import binary_risk, count_torch_flops, idle_power, measure_gpu_energy, measure_repeated, torch_gpu_warmup

EO = Path("/mnt/c/Users/Pixilate2/Desktop/Personal/EO-Proyecto")
sys.path.insert(0, str(EO))
from src import datos, transformer  # noqa: E402  (código de EO, no se duplica)

PESOS = Path.home() / "jic-i2" / "bert-mini-t15.pt"
# Mejor bert-mini de EO por r̂ de validación (trial 15).
TRIAL = {"modelo": "bert-mini", "lr": 3.516220213350915e-05, "epocas": 2, "max_len": 256}
SEMILLA = 0
PRECISIONES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
ATENCIONES = ("eager", "sdpa")
LOTES = (1, 32, 256)
SALIDA = Path("pixilate/resultados")


def textos_val():
    t = datos.cargar_imdb(EO / "datos" / "imdb")
    return t


def cargar_modelo(prec: str, atn: str) -> torch.nn.Module:
    from transformers import AutoModelForSequenceClassification, BertConfig

    ruta = transformer.MODELOS[TRIAL["modelo"]][0]
    config = BertConfig.from_pretrained(ruta, num_labels=1)
    modelo = AutoModelForSequenceClassification.from_config(config, attn_implementation=atn)
    modelo.load_state_dict(torch.load(PESOS, map_location="cpu"))
    return modelo.to("cuda", dtype=PRECISIONES[prec]).eval()


def tokens(textos: tuple[str, ...]) -> dict[str, torch.Tensor]:
    from transformers import BertTokenizerFast

    tok = BertTokenizerFast.from_pretrained(transformer.MODELOS[TRIAL["modelo"]][0])
    return transformer.tokenizar(tok, textos, TRIAL["max_len"], torch.device("cuda"))


def logits(modelo, X, idx) -> torch.Tensor:
    return modelo(input_ids=X["input_ids"][idx], attention_mask=X["attention_mask"][idx]).logits.squeeze(1)


def entrenar(_args) -> None:
    t = textos_val()
    base, tok = transformer.cargar(TRIAL["modelo"], SEMILLA)
    X = transformer.tokenizar(tok, t.train, TRIAL["max_len"], torch.device("cuda"))
    y = torch.tensor(t.y_train, device="cuda")
    with measure_gpu_energy() as m:
        # bf16 con autocast, igual que en EO; la semilla del trial en EO es la de _semilla(p),
        # aquí basta una fija: el punto es tener unos pesos, no reproducir el trial.
        modelo = transformer.entrenar(base, X, y, lr=TRIAL["lr"], epocas=TRIAL["epocas"], semilla=SEMILLA)
    PESOS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), PESOS)
    print(f"E_train {m.result.joules:.0f} J en {m.result.seconds:.0f} s; pesos en {PESOS}")
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / "i2_entrenamiento.csv").write_text(
        f"joules,seconds,method\n{m.result.joules},{m.result.seconds},{m.result.method}\n"
    )


@torch.inference_mode()
def riesgo(_args) -> None:
    t = textos_val()
    X = tokens(t.val)
    y = t.y_val
    filas = []
    for prec, atn in itertools.product(PRECISIONES, ATENCIONES):
        modelo = cargar_modelo(prec, atn)
        n = len(y)
        z = torch.cat([logits(modelo, X, slice(i, min(i + 256, n))).float() for i in range(0, n, 256)])
        p = torch.sigmoid(z).cpu().numpy().astype(np.float64)
        r = binary_risk(y, p)
        acc = float(((p > 0.5) == (y > 0.5)).mean())
        print(f"{prec:5} {atn:6} r̂ {r:.5f}  accuracy {acc:.4f}")
        filas.append({"precision": prec, "atencion": atn, "riesgo": r, "accuracy": acc, "n_val": n})
        del modelo
    escribir(SALIDA / "i2_riesgo.csv", filas)


def tarea(modelo, X, lote: int):
    idx = slice(0, lote)

    @torch.inference_mode()
    def f():
        return logits(modelo, X, idx)

    return f


def tope_vigente() -> float:
    import pynvml

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    return pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0


def energia(args) -> None:
    torch.cuda.set_per_process_memory_fraction(0.6)
    tope = tope_vigente()
    print(f"Tope de potencia vigente: {tope:.0f} W")
    t = textos_val()
    X = tokens(t.val[: max(LOTES)])
    modelos = {(p, a): cargar_modelo(p, a) for p, a in itertools.product(PRECISIONES, ATENCIONES)}
    configs = list(itertools.product(PRECISIONES, ATENCIONES, LOTES))
    tareas = {c: tarea(modelos[c[:2]], X, c[2]) for c in configs}
    flops = {c: count_torch_flops(tareas[c]).total for c in configs}

    reposo_ini = idle_power(args.idle_seconds)
    print(f"P_idle inicial: {reposo_ini.mean_watts:.2f} W")
    filas = []
    for rep in range(args.reps):
        orden = configs[rep % len(configs):] + configs[: rep % len(configs)]
        for c in orden:
            m, _ = measure_repeated(tareas[c], args.min_seconds, warmup=torch_gpu_warmup)
            prec, atn, lote = c
            filas.append({
                "tope_w": tope, "precision": prec, "atencion": atn, "lote": lote, "rep": rep,
                "flops": flops[c], "joules": m.joules, "seconds": m.seconds, "runs": m.runs,
                "watts": m.window.mean_watts, "method": m.method,
            })
        print(f"  rep {rep} lista")
    reposo_fin = idle_power(args.idle_seconds)
    p_idle = (reposo_ini.mean_watts + reposo_fin.mean_watts) / 2
    print(f"P_idle final: {reposo_fin.mean_watts:.2f} W")
    for f in filas:
        f.update(p_idle_start=reposo_ini.mean_watts, p_idle_end=reposo_fin.mean_watts,
                 dynamic_joules=f["joules"] - p_idle * f["seconds"])
    escribir(SALIDA / f"i2_energia_{datetime.now():%Y%m%d_%H%M}_{tope:.0f}w.csv", filas)


def perfil(args) -> None:
    """Una pasada medible por ncu (`--profile-from-start off`)."""
    t = textos_val()
    X = tokens(t.val[: args.lote])
    f = tarea(cargar_modelo(args.precision, args.atencion), X, args.lote)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    f()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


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
    sub.add_parser("entrenar")
    sub.add_parser("riesgo")
    e = sub.add_parser("energia")
    e.add_argument("--reps", type=int, default=5)
    e.add_argument("--min-seconds", type=float, default=2.0)
    e.add_argument("--idle-seconds", type=float, default=20.0)
    pf = sub.add_parser("perfil")
    pf.add_argument("--precision", choices=list(PRECISIONES), required=True)
    pf.add_argument("--atencion", choices=ATENCIONES, required=True)
    pf.add_argument("--lote", type=int, required=True)
    args = p.parse_args()
    t0 = time.perf_counter()
    {"entrenar": entrenar, "riesgo": riesgo, "energia": energia, "perfil": perfil}[args.cmd](args)
    print(f"Duración: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
