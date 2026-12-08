"""
I2: bytes de DRAM por configuración con Nsight Compute, para el modelo físico
`E = e_flop·FLOPs + e_byte·bytes (+ P_static·t)`.

I1 mostró que la memoria pico no explica la energía (flash y efficient tienen
el mismo pico y hasta 1.9× de diferencia). Aquí se mide el tráfico total:
`dram__bytes_read.sum + dram__bytes_write.sum` sumado sobre todos los kernels
de una pasada. También `lts__t_bytes.sum` (tráfico de L2), por si el costo
sigue a la jerarquía completa y no solo a la DRAM.

Uso (WSL de Pixilate):
    python pixilate/i2_ncu.py analitico         # bytes con jic.count_torch_bytes, sin contadores
    python pixilate/i2_ncu.py correr            # todas las configuraciones de E3 y bert-mini
    python pixilate/i2_ncu.py e3 --seq 1024 --mode forward --backend flash --batch 4   # una pasada (lo llama ncu)

Limitaciones de la medición:
- ncu repite cada kernel y vacía las cachés entre pasadas (`--cache-control all`):
  los bytes son de caché fría. Corridos uno tras otro, parte del tráfico de un
  kernel pequeño puede quedarse en los 3 MB de L2 de la 3060.
- La duración la da la medición de energía, no ncu (ncu fija los relojes).
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import subprocess
import sys
from pathlib import Path

import torch

NCU = "/usr/local/cuda/bin/ncu"
METRICAS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum")
E3_PUNTOS = [(4, L) for L in (512, 1024, 2048, 4096)] + [(2, 4096)]
E3_MODOS = ("forward", "train")
E3_BACKENDS = ("math", "flash", "efficient", "manual")


def pasada_e3(args) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from e3_atencion import make_inputs, make_task

    q, k, v = make_inputs(args.batch, 16, args.seq, 64, args.mode == "train")
    f = make_task(args.backend, args.mode, q, k, v)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    f()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def perfilar(comando: list[str]) -> dict[str, float]:
    """Corre `comando` bajo ncu y suma cada métrica sobre todos los kernels."""
    salida = subprocess.run(
        [NCU, "--profile-from-start", "off", "--metrics", ",".join(METRICAS),
         "--csv", "--print-units", "base", *comando],
        capture_output=True, text=True,
    )
    lineas = [l for l in salida.stdout.splitlines() if l.startswith('"')]
    if not lineas:
        raise RuntimeError(f"ncu sin datos: {salida.stdout[-400:]} {salida.stderr[-400:]}")
    total = dict.fromkeys(METRICAS, 0.0)
    kernels = set()
    for fila in csv.DictReader(io.StringIO("\n".join(lineas))):
        total[fila["Metric Name"]] += float(fila["Metric Value"].replace(",", ""))
        kernels.add(fila["ID"])
    return {**total, "kernels": len(kernels)}


def correr(args) -> None:
    py = sys.executable
    aqui = Path(__file__).parent
    filas = []
    objetivos = []
    for (b, L), modo, be in itertools.product(E3_PUNTOS, E3_MODOS, E3_BACKENDS):
        if be == "math" and modo == "train" and L == 4096 and b == 4:
            continue  # sin memoria en E3
        objetivos.append(({"experimento": "e3", "batch": b, "seq": L, "mode": modo, "backend": be},
                          [py, str(aqui / "i2_ncu.py"), "e3", "--seq", str(L), "--mode", modo,
                           "--backend", be, "--batch", str(b)]))
    from i2_bert import ATENCIONES, LOTES, PRECISIONES

    for prec, atn, lote in itertools.product(PRECISIONES, ATENCIONES, LOTES):
        objetivos.append(({"experimento": "bert", "precision": prec, "atencion": atn, "lote": lote},
                          [py, str(aqui / "i2_bert.py"), "perfil", "--precision", prec,
                           "--atencion", atn, "--lote", str(lote)]))
    if args.solo:
        objetivos = [o for o in objetivos if o[0]["experimento"] == args.solo]
    for clave, comando in objetivos:
        try:
            m = perfilar(comando)
        except RuntimeError as e:
            print(f"{clave}: {e}")
            continue
        fila = {"experimento": "", "batch": "", "seq": "", "mode": "", "backend": "",
                "precision": "", "atencion": "", "lote": "", **clave, **m}
        print(f"{clave}: {(m['dram__bytes_read.sum'] + m['dram__bytes_write.sum']) / 2**20:.1f} MiB DRAM, "
              f"{m['kernels']} kernels")
        filas.append(fila)
    ruta = Path("pixilate/resultados") / f"i2_bytes{'_' + args.solo if args.solo else ''}.csv"
    with ruta.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"Guardado: {ruta}")


def analitico(_args) -> None:
    """Bytes del modelo sin fusionar (`count_torch_bytes`) para las mismas configuraciones."""
    sys.path.insert(0, str(Path(__file__).parent))
    from e3_atencion import make_inputs, make_task
    from i2_bert import ATENCIONES, LOTES, PRECISIONES, cargar_modelo, tarea, textos_val, tokens
    from jic import count_torch_bytes

    vacio = {"experimento": "", "batch": "", "seq": "", "mode": "", "backend": "",
             "precision": "", "atencion": "", "lote": ""}
    filas = []
    for (b, L), modo, be in itertools.product(E3_PUNTOS, E3_MODOS, E3_BACKENDS):
        if be == "math" and modo == "train" and L == 4096 and b == 4:
            continue
        q, k, v = make_inputs(b, 16, L, 64, modo == "train")
        c = count_torch_bytes(make_task(be, modo, q, k, v))
        n = c.total
        filas.append({**vacio, "experimento": "e3", "batch": b, "seq": L, "mode": modo, "backend": be,
                      "bytes": n, "ops": c.operations})
        print(f"e3 b{b} L{L} {modo} {be}: {n / 2**20:.0f} MiB")
        del q, k, v
        torch.cuda.empty_cache()
    X = tokens(textos_val().val[: max(LOTES)])
    for prec, atn in itertools.product(PRECISIONES, ATENCIONES):
        modelo = cargar_modelo(prec, atn)
        for lote in LOTES:
            c = count_torch_bytes(tarea(modelo, X, lote))
            n = c.total
            filas.append({**vacio, "experimento": "bert", "precision": prec, "atencion": atn, "lote": lote,
                          "bytes": n, "ops": c.operations})
            print(f"bert {prec} {atn} b{lote}: {n / 2**20:.1f} MiB")
    ruta = Path("pixilate/resultados/i2_bytes_analitico.csv")
    with ruta.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"Guardado: {ruta}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("analitico")
    c = sub.add_parser("correr")
    c.add_argument("--solo", choices=("e3", "bert"))
    e = sub.add_parser("e3")
    e.add_argument("--seq", type=int, required=True)
    e.add_argument("--mode", choices=E3_MODOS, required=True)
    e.add_argument("--backend", choices=E3_BACKENDS, required=True)
    e.add_argument("--batch", type=int, required=True)
    args = p.parse_args()
    {"correr": correr, "e3": pasada_e3, "analitico": analitico}[args.cmd](args)


if __name__ == "__main__":
    main()
