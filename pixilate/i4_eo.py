"""
I4 (incertidumbre) sobre el código del proyecto de EO. Se corre desde la carpeta de EO
en Pixilate (`Desktop\\Personal\\EO-Proyecto`) para importar su `src`:

    python i4_eo.py deviances            # deviance por ejemplo de cada trial (punto 6)
    python i4_eo.py muestreadores        # TPE y NSGA-II con semillas 1 a 4 (punto 9)
    python i4_eo.py todo
    python i4_eo.py semillas             # 10 semillas de los modelos que empatan (punto 6)

Todo va a `resultados-i4/`; los resultados de EO no se tocan. Cada paso se salta si su
archivo ya existe, así que relanzar el mismo comando sigue donde iba.

- `deviances`: reentrena cada trial completo con sus hiperparámetros y su semilla, una
  sola vez y sin medir energía (la energía ya está medida en EO), y guarda la deviance
  binaria de cada ejemplo de validación. `riesgo` debe reproducir el de EO.
- `muestreadores`: la búsqueda de EO tal cual, con la semilla del muestreador cambiada.
  La semilla de entrenamiento sigue en 0. La semilla 0 es la corrida original de EO.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from src import estudio  # noqa: E402
from src.medicion import Medicion  # noqa: E402

SALIDA = Path.cwd() / "resultados-i4"
ESTUDIOS = ("smoking-logistica", "smoking-mlp", "imdb-logistica", "imdb-mlp", "imdb-transformer")
BUSQUEDAS = {"smoking-mlp": 60, "imdb-mlp": 40}  # mismos trials que en EO
SEMILLAS = (1, 2, 3, 4)
_EPS = 1e-15


def _sin_medir(tarea, min_segundos: float = 2.0):
    return Medicion(float("nan"), float("nan"), 1, "sin-medir"), tarea()


# Los que empatan o deciden en `i4_resumen.py` (μ = 0 y μ del LP).
ELEGIDOS = {
    "smoking-mlp": (0, 45, 26, 52, 53, 34, 27, 51),
    "imdb-mlp": (16, 37, 35, 13),
    "imdb-transformer": (16, 17, 19),
}
N_SEMILLAS = 10


def deviances(nombre: str, numeros: tuple[int, ...] | None = None, semillas: tuple[int, ...] = (0,)) -> None:
    sufijo = "deviances" if numeros is None else "semillas"
    destino = SALIDA / f"{nombre}-{sufijo}.npz"
    if destino.exists():
        print(f"ya existe {destino.name}")
        return
    capturado: dict[str, np.ndarray] = {}
    original = estudio._metricas_binarias

    def capturar(y_val, p_val, m_train, m_inf):
        capturado["y"], capturado["p"] = y_val.cpu().numpy(), p_val.cpu().numpy()
        return original(y_val, p_val, m_train, m_inf)

    medir = estudio.medir
    estudio._metricas_binarias = capturar
    estudio.medir = _sin_medir
    df = pd.read_csv(estudio.RESULTADOS / f"{nombre}.csv").query("state == 'COMPLETE'")
    if numeros is not None:
        df = df[df["number"].isin(numeros)]
    filas = [{**f, "semilla": s} for f in df.to_dict("records") for s in semillas]
    est = estudio._iniciar(nombre)
    columnas, nuevos = [], []
    for fila in filas:
        m = est.evaluar(fila)
        y, p = capturado["y"].astype(float), np.clip(capturado["p"].astype(float), _EPS, 1 - _EPS)
        columnas.append((-2 * (y * np.log(p) + (1 - y) * np.log1p(-p))).astype(np.float32))
        nuevos.append(m["riesgo"])
        print(f"{nombre} trial {fila['number']} semilla {fila['semilla']}: "
              f"{fila['riesgo']:.5f} -> {m['riesgo']:.5f}", flush=True)
    SALIDA.mkdir(exist_ok=True)
    np.savez_compressed(
        destino,
        dev=np.stack(columnas, axis=1),
        number=np.array([f["number"] for f in filas]),
        semilla=np.array([f["semilla"] for f in filas]),
        riesgo_eo=np.array([f["riesgo"] for f in filas]),
        riesgo=np.array(nuevos),
    )
    estudio._metricas_binarias, estudio.medir = original, medir  # las búsquedas sí miden


def muestreadores() -> None:
    SALIDA.mkdir(exist_ok=True)
    estudio.RESULTADOS = SALIDA  # csv, json y optuna.db de estas búsquedas
    for s in SEMILLAS:
        estudio.MUESTREADORES[f"tpe-s{s}"] = lambda s=s: optuna.samplers.TPESampler(seed=s)
        estudio.MUESTREADORES[f"nsga2-s{s}"] = lambda s=s: optuna.samplers.NSGAIISampler(
            population_size=10, seed=s
        )
    for nombre, trials in BUSQUEDAS.items():
        for s in SEMILLAS:
            for m in ("tpe", "nsga2"):
                clave = f"{m}-s{s}"
                if (SALIDA / f"{nombre}-{clave}.csv").exists():
                    print(f"ya existe {nombre}-{clave}")
                    continue
                print(f"== {nombre} {clave}", flush=True)
                estudio.buscar(nombre, trials, 30.0, clave)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("accion", choices=("deviances", "muestreadores", "todo", "semillas"))
    p.add_argument("--esperar", help="archivo de resultados-i4 que debe existir antes de empezar")
    a = p.parse_args()
    if a.esperar:
        import time

        while not (SALIDA / a.esperar).exists():
            time.sleep(60)
    if a.accion == "semillas":
        for n, numeros in ELEGIDOS.items():
            deviances(n, numeros, tuple(range(N_SEMILLAS)))
    if a.accion in ("deviances", "todo"):
        for n in ESTUDIOS:
            deviances(n)
    if a.accion in ("muestreadores", "todo"):
        muestreadores()
