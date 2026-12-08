"""
Resumen de I4 en Aerilate, con lo que `i4_eo.py` dejó en `resultados/i4/` y los datos
de EO en `tutorial/eo/`:

    python pixilate/i4_resumen.py

1. Empates con error estándar al presupuesto de EO (smoking 20 J, IMDb 30 J) y con μ = 0.
2. Bootstrap de la decisión: ejemplos de validación y ruido de energía.
3. Variación por semilla de entrenamiento: 10 semillas en validación de los modelos que
   empatan, contra el error pareado de validación.
4. N_inf incierto en smoking con presupuesto de vida de 300 J.
5. Hipervolumen de TPE y NSGA-II con cinco semillas.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from jic import (  # noqa: E402
    Candidate,
    LifecycleCandidate,
    bootstrap_selection,
    cheapest_tied,
    hypervolume,
    jic_ties,
    n_inf_decisions,
    perfect_information,
    shadow_price,
)
from tutorial import datos  # noqa: E402

I4 = RAIZ / "pixilate" / "resultados" / "i4"
PRESUPUESTO = {"smoking": 20.0, "imdb": 30.0}
pd.options.display.float_format = "{:.4g}".format
pd.options.display.width = 160


def matriz(dataset: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Deviances (ejemplos, trials) de todas las familias, alineadas con `cargar_eo`."""
    df = datos.cargar_eo(dataset)
    bloques, nombres = [], []
    for familia in datos.FAMILIAS:
        ruta = I4 / f"{dataset}-{familia}-deviances.npz"
        if not ruta.exists():
            continue
        z = np.load(ruta)
        bloques.append(z["dev"].astype(float))
        nombres += [familia[:3] + str(n) for n in z["number"]]
        dif = np.abs(z["riesgo"] - z["riesgo_eo"]).max()
        print(f"{dataset}-{familia}: {len(z['number'])} trials, |r̂ reentrenado − r̂ de EO| máx. {dif:.2e}")
    df = df.set_index("nombre").loc[nombres].reset_index()
    return np.hstack(bloques), df


def cv_energia(dataset: str) -> pd.Series:
    """CV de E_train por trial al repetir la medición en EO."""
    tablas = []
    for familia in datos.FAMILIAS:
        ruta = datos.EO / f"{dataset}-{familia}-repeticiones.csv"
        if ruta.exists():
            r = pd.read_csv(ruta)
            g = r.groupby("number")["e_train"]
            tablas.append((g.std() / g.mean()).rename(lambda n: familia[:3] + str(n)))
    return pd.concat(tablas)


def empates(dataset: str, dev: np.ndarray, df: pd.DataFrame, cv: pd.Series) -> None:
    B = PRESUPUESTO[dataset]
    nombres, costos = list(df["nombre"]), df["e_train"].to_numpy()
    cv_trial = cv.reindex(nombres).fillna(cv.median()).to_numpy()
    sp = shadow_price([Candidate(n, r, c) for n, r, c in zip(nombres, dev.mean(0), costos)], B)
    print(f"\n== {dataset}, B = {B} J: μ = {sp.mu:.4g}, modelo único {sp.best_single.name}, "
          f"CV de energía mediano {cv.median():.3f}")
    for mu, etiqueta in ((0.0, "μ = 0 (solo r̂)"), (sp.mu, "μ del LP")):
        t = jic_ties(dev, costos, mu, nombres, cost_se=costos * cv_trial)
        tabla = pd.DataFrame([x.__dict__ for x in t if x.tied or x.delta < 4 * x.se])
        print(f"-- {etiqueta}: empatan {sum(x.tied for x in t)}; regla de 1 EE: {cheapest_tied(t).name}")
        print(tabla[["name", "risk", "cost_joules", "delta", "se", "tied"]].head(12).to_string(index=False))
        tabla.assign(dataset=dataset, mu=mu).to_csv(I4 / f"empates-{dataset}-{'mu0' if mu == 0 else 'lp'}.csv", index=False)

    boot = bootstrap_selection(dev, costos, B, nombres, cost_cv=cv_trial, n_boot=1000)
    res = pd.DataFrame({"nombre": nombres, "p_best": boot.p_best, "p_hull": boot.p_hull, "costo": costos,
                        "riesgo": dev.mean(0)})
    res = res[(res.p_best > 0) | (res.p_hull > 0.05)].sort_values("p_best", ascending=False)
    lo, hi = boot.mu_interval(0.9)
    print(f"-- bootstrap (1000, ejemplos + energía): μ 90 % en [{lo:.4g}, {hi:.4g}] (punto {sp.mu:.4g})")
    print(res.head(10).to_string(index=False))
    res.to_csv(I4 / f"bootstrap-{dataset}.csv", index=False)


def semillas(dataset: str, dev: np.ndarray, df: pd.DataFrame) -> None:
    """
    DE de r̂ entre 10 semillas (validación) por modelo, y empates con μ = 0 contando la
    semilla: EE² = Var pareada / n + DE_i² + DE_ganador² (una semilla por modelo, como en
    la búsqueda).
    """
    de, ee_par = {}, {}
    for familia in datos.FAMILIAS:
        ruta = I4 / f"{dataset}-{familia}-semillas.npz"
        if not ruta.exists():
            continue
        z = np.load(ruta)
        r = pd.DataFrame({"number": z["number"], "semilla": z["semilla"], "riesgo": z["dev"].mean(0)})
        for n, g in r.groupby("number"):
            de[familia[:3] + str(n)] = g["riesgo"].std()
    nombres = list(df["nombre"])
    w = int(np.argmin(dev.mean(0)))
    filas = []
    for nombre, s in de.items():
        i = nombres.index(nombre)
        d = dev[:, i] - dev[:, w]
        ee = d.std(ddof=1) / math.sqrt(len(d))
        de_w = de.get(nombres[w], 0.0)
        total = math.sqrt(ee**2 + s**2 + (de_w**2 if i != w else 0.0)) if i != w else 0.0
        filas.append({"nombre": nombre, "riesgo": d.mean() + dev[:, w].mean(), "delta": d.mean(), "de_semilla": s,
                      "ee_pareado": ee, "ee_total": total, "empata_val": d.mean() <= ee,
                      "empata_total": d.mean() <= total})
    tabla = pd.DataFrame(filas).sort_values("delta")
    print(f"\n-- {dataset}: 10 semillas en validación, empates con μ = 0 contra {nombres[w]}")
    print(tabla.to_string(index=False))
    tabla.to_csv(I4 / f"semillas-{dataset}.csv", index=False)


def n_inf(dataset: str = "smoking", B: float = 300.0) -> None:
    vida = datos.ciclo_de_vida(datos.cargar_eo(dataset))
    print(f"\n== N_inf incierto, {dataset}, B = {B} J (lognormal, mediana fija, σ en órdenes de magnitud)")
    filas = []
    rng = np.random.default_rng(0)
    for mediana in (1e6, 1e7, 1e8):
        for sigma10 in (0.0, 0.5, 1.0):
            n = mediana * 10 ** (sigma10 * rng.standard_normal(20_000))
            pi = perfect_information(vida, B, n)
            for r in n_inf_decisions(vida, B, n, alpha=0.05):
                filas.append({
                    "mediana": mediana, "sigma_dec": sigma10, "regla": r.rule, "n_eff": r.n_inf,
                    "elige": r.choice.best_single.name if r.choice else "-",
                    "riesgo": r.choice.best_single.risk if r.choice else math.nan,
                    "viola": r.violation, "riesgo_info_perfecta": pi.risk, "sin_modelo": pi.infeasible,
                })
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))
    tabla.to_csv(I4 / f"n_inf-{dataset}.csv", index=False)


def muestreadores(dataset: str) -> None:
    filas = []
    for m, sufijo0 in (("TPE", ""), ("NSGA-II", "-nsga2")):
        rutas = {0: datos.EO / f"{dataset}-mlp{sufijo0}.csv"}
        rutas |= {s: I4 / f"{dataset}-mlp-{'tpe' if m == 'TPE' else 'nsga2'}-s{s}.csv" for s in (1, 2, 3, 4)}
        for s, ruta in rutas.items():
            if ruta.exists():
                d = pd.read_csv(ruta).query("state == 'COMPLETE'")
                p_idle = json.loads(ruta.with_suffix(".json").read_text(encoding="utf-8"))["p_idle_w"]
                filas.append({"muestreador": m, "semilla": s, "trials": d, "p_idle": p_idle})
    todos = pd.concat([f["trials"] for f in filas])
    ref = (todos["e_train"].max(), todos["riesgo"].max())
    tabla = pd.DataFrame([
        {"muestreador": f["muestreador"], "semilla": f["semilla"], "trials": len(f["trials"]),
         "hv": hypervolume([Candidate(str(r.number), r.riesgo, r.e_train) for r in f["trials"].itertuples()], ref),
         "min_riesgo": f["trials"]["riesgo"].min(), "min_e_train": f["trials"]["e_train"].min(),
         "p_idle": f["p_idle"]}
        for f in filas
    ])
    print(f"\n== {dataset}: hipervolumen en (log10 E_train, r̂), referencia {ref[0]:.4g} J, {ref[1]:.4g} nats")
    print(tabla.to_string(index=False))
    for etiqueta, t in (("todas", tabla), ("semillas 1 a 4 (misma sesión)", tabla[tabla.semilla > 0])):
        g = t.groupby("muestreador")["hv"]
        print(f"-- {etiqueta}")
        print(pd.DataFrame({"media": g.mean(), "de": g.std(), "n": g.size()}).to_string())
    # Mismo número de semilla en ambos: diferencia pareada por semilla (el muestreador es lo único que cambia).
    par = tabla.pivot(index="semilla", columns="muestreador", values="hv")
    print("-- TPE − NSGA-II por semilla:", np.round((par["TPE"] - par["NSGA-II"]).to_numpy(), 3))
    tabla.to_csv(I4 / f"muestreadores-{dataset}.csv", index=False)


if __name__ == "__main__":
    for ds in ("smoking", "imdb"):
        dev, df = matriz(ds)
        empates(ds, dev, df, cv_energia(ds))
        semillas(ds, dev, df)
    n_inf()
    for ds in ("smoking", "imdb"):
        muestreadores(ds)
