"""
Carga de los resultados medidos que usa tutorial.ipynb.

- `eo/`: búsquedas de Optuna del proyecto de Estimación Óptima (RTX 3060, 2026-12-06).
  Un CSV por dataset y familia, con un JSON de metadatos (P_idle, GPU, versiones).
- `../pixilate/resultados/i2_*`: bert-mini corrido de 18 formas con tres topes de potencia (I2).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from jic import LifecycleCandidate

AQUI = Path(__file__).resolve().parent
EO = AQUI / "eo"
I2 = AQUI.parent / "pixilate" / "resultados"
FAMILIAS = ("logistica", "mlp", "transformer")


def cargar_eo(dataset: str) -> pd.DataFrame:
    """
    Trials completos de todas las familias del dataset ('smoking' o 'imdb'), con TPE.
    `nombre` es la familia abreviada más el número de trial (mlp45, log31, tra3), como en EO.
    `e_train_din` quita lo que la GPU gasta en reposo: E_train − P_idle·t_train.
    """
    tablas = []
    for familia in FAMILIAS:
        ruta = EO / f"{dataset}-{familia}.csv"
        if not ruta.exists():
            continue
        p_idle = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))["p_idle_w"]
        df = pd.read_csv(ruta).query("state == 'COMPLETE'")
        tablas.append(
            df.assign(
                familia=familia,
                nombre=familia[:3] + df["number"].astype(str),
                e_train_din=df["e_train"] - p_idle * df["t_train"],
            )
        )
    return pd.concat(tablas, ignore_index=True)


def ciclo_de_vida(df: pd.DataFrame, energia: str = "e_train") -> list[LifecycleCandidate]:
    """Un `LifecycleCandidate` por trial. `energia='e_train_din'` usa la energía dinámica."""
    return [LifecycleCandidate(r.nombre, r.riesgo, getattr(r, energia), r.e_inf) for r in df.itertuples()]


def cargar_muestreadores(dataset: str) -> pd.DataFrame:
    """Los MLP del dataset buscados con TPE y con NSGA-II, con los mismos trials."""
    return pd.concat(
        [
            pd.read_csv(EO / f"{dataset}-mlp{sufijo}.csv").query("state == 'COMPLETE'").assign(muestreador=m)
            for m, sufijo in (("TPE", ""), ("NSGA-II", "-nsga2"))
        ],
        ignore_index=True,
    )


def cargar_prueba(dataset: str) -> pd.DataFrame:
    """Modelos elegidos en EO, reentrenados con varias semillas y evaluados una vez en prueba."""
    tablas = []
    for familia in FAMILIAS:
        ruta = EO / f"{dataset}-{familia}-prueba.csv"
        if ruta.exists():
            df = pd.read_csv(ruta)
            tablas.append(df.assign(familia=familia, nombre=familia[:3] + df["number"].astype(str)))
    return (
        pd.concat(tablas, ignore_index=True)
        .groupby(["familia", "nombre"], as_index=False)
        .agg(riesgo=("riesgo", "mean"), accuracy=("accuracy", "mean"), e_train=("e_train", "mean"),
             e_inf=("e_inf", "mean"), semillas=("semilla", "size"))
    )


def ejecuciones_bert() -> tuple[float, pd.DataFrame]:
    """
    E_train de bert-mini y una fila por configuración de ejecución (tope, precisión,
    atención, lote) con su r̂ y su energía por predicción. Solo las tres sesiones con tope
    distinto; la cuarta es el control a 170 W.
    """
    e_train = float(pd.read_csv(I2 / "i2_entrenamiento.csv")["joules"].iloc[0])
    riesgo = pd.read_csv(I2 / "i2_riesgo.csv")[["precision", "atencion", "riesgo"]]
    sesiones = sorted(I2.glob("i2_energia_*.csv"))[:3]
    energia = pd.concat([pd.read_csv(r) for r in sesiones], ignore_index=True)
    energia["e_inf"] = energia["joules"] / energia["lote"]
    tabla = (
        energia.groupby(["tope_w", "precision", "atencion", "lote"], as_index=False)["e_inf"].mean()
        .merge(riesgo, on=["precision", "atencion"])
    )
    tabla["tope_w"] = tabla["tope_w"].astype(int)
    return e_train, tabla
