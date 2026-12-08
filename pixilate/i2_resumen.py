"""
Resumen de I2 (corre en cualquier máquina con `jic`):

1. e_inf por configuración de ejecución de bert-mini (precisión, atención, lote, tope).
2. JIC sobre esas configuraciones: qué vértices tiene la envolvente convexa con N_inf dado.
3. Modelo físico E = e_flop·FLOPs + e_byte·bytes (+ P_static·t) ajustado con E3 y bert-mini:
   coeficientes, error dentro de muestra, dejando una configuración fuera y de un
   experimento al otro.

    python pixilate/i2_resumen.py [--n-inf 1e6]
"""

from __future__ import annotations

import argparse
import csv
import glob
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from jic import Candidate, lower_convex_hull, shadow_price

R = Path("pixilate/resultados")
cv = lambda x: st.stdev(x) / st.mean(x) if len(x) > 1 else 0.0


def leer(ruta) -> list[dict]:
    return list(csv.DictReader(open(ruta)))


def energia_bert() -> dict[tuple, dict]:
    """(sesión, tope, prec, atn, lote) → medias por ejemplo. Una sesión por archivo, en orden."""
    out = {}
    for s, ruta in enumerate(sorted(glob.glob(str(R / "i2_energia_*.csv")))):
        g = defaultdict(list)
        for r in leer(ruta):
            g[(s, round(float(r["tope_w"])), r["precision"], r["atencion"], int(r["lote"]))].append(r)
        for k, rs in g.items():
            lote = k[-1]
            j = [float(r["joules"]) / lote for r in rs]
            # P_idle final: el inicial se mide recién cargados los modelos, con la GPU en reloj alto.
            pi = float(rs[0]["p_idle_end"])
            din = [float(r["joules"]) - pi * float(r["seconds"]) for r in rs]
            d = [x / lote for x in din]
            out[k] = {
                "e_inf": st.mean(j), "cv": cv(j), "e_din": st.mean(d), "cv_din": cv(d),
                "s": st.mean(float(r["seconds"]) for r in rs) / lote,
                "w": st.mean(float(r["watts"]) for r in rs),
                "flops": int(rs[0]["flops"]) / lote, "p_idle": pi,
                "joules_run": st.mean(float(r["joules"]) for r in rs),
                "din_run": st.mean(din),
                "s_run": st.mean(float(r["seconds"]) for r in rs),
            }
    return out


def tabla_energia(E) -> None:
    print("== e_inf de bert-mini por configuración (por ejemplo) ==")
    print(f"{'ses':>3} {'tope':>4} {'prec':5} {'atn':6} {'lote':>4} {'mJ/ej':>8} {'CV':>6} "
          f"{'mJ din':>8} {'CV din':>6} {'ms/ej':>8} {'W':>6} {'GFLOP/ej':>8}")
    for k in sorted(E):
        v = E[k]
        print(f"{k[0]:>3} {k[1]:>4} {k[2]:5} {k[3]:6} {k[4]:>4} {v['e_inf'] * 1e3:>8.3f} {v['cv']:>6.1%} "
              f"{v['e_din'] * 1e3:>8.3f} {v['cv_din']:>6.1%} {v['s'] * 1e3:>8.3f} {v['w']:>6.1f} "
              f"{v['flops'] / 1e9:>8.2f}")
    sesiones = sorted({(k[0], k[1]) for k in E})
    print("Sesiones:", ", ".join(f"{s}: {t} W" for s, t in sesiones))
    # deriva: la primera y la última sesión con el mismo tope
    por_tope = defaultdict(list)
    for s, t in sesiones:
        por_tope[t].append(s)
    for t, ss in por_tope.items():
        if len(ss) > 1:
            a, b = ss[0], ss[-1]
            rel = [E[(b, *k[1:])]["e_inf"] / E[k]["e_inf"] - 1 for k in E if k[0] == a and (b, *k[1:]) in E]
            print(f"Deriva {t} W entre sesión {a} y {b}: mediana {st.median(rel):+.1%}, "
                  f"rango {min(rel):+.1%} a {max(rel):+.1%}")


def jic(E, n_inf: float) -> None:
    riesgo = {(r["precision"], r["atencion"]): float(r["riesgo"]) for r in leer(R / "i2_riesgo.csv")}
    e_train = float(leer(R / "i2_entrenamiento.csv")[0]["joules"])
    print(f"\n== JIC sobre configuraciones de ejecución (E_train = {e_train:.0f} J, N_inf = {n_inf:.0e}) ==")
    for (p, a), r in sorted(riesgo.items()):
        print(f"  r̂ {p:5} {a:6} {r:.5f}")
    primera = {}  # cada tope con su primera sesión
    for k in sorted(E):
        primera.setdefault(k[1:], E[k])
    cands = [Candidate(f"{p}/{a}/b{l}/{t}W", riesgo[(p, a)], e_train + n_inf * v["e_inf"])
             for (t, p, a, l), v in primera.items()]
    base = next(c for c in cands if c.name == "fp32/sdpa/b1/170W")
    hull = lower_convex_hull(cands)
    print(f"Base (fp32, sdpa, lote 1, 170 W): r̂ {base.risk:.5f}, C {base.cost_joules:.0f} J")
    print("Envolvente convexa inferior:")
    for c in hull:
        print(f"  {c.name:22} r̂ {c.risk:.5f}  C {c.cost_joules:>12.0f} J  ({c.cost_joules / base.cost_joules:.3f} × base)")
    mid = (hull[0].cost_joules + hull[-1].cost_joules) / 2 if len(hull) > 1 else hull[0].cost_joules
    sp = shadow_price(cands, mid)
    print(f"B = {mid:.0f} J: μ = {sp.mu:.3e} nats/J, mejor único {sp.best_single.name}, brecha {sp.duality_gap:.2e}")


def _clave(r) -> tuple:
    if r["experimento"] == "e3":
        return ("e3", int(r["batch"]), int(r["seq"]), r["mode"], r["backend"])
    return ("bert", r["precision"], r["atencion"], int(r["lote"]))


def datos_modelo(E) -> list[dict]:
    """Una fila por configuración con bytes (ncu o analíticos): E3 (todas bf16) y bert-mini (sesión 0)."""
    bytes_, ops = {}, {}
    # Con contadores de ncu (i2_bytes.csv) se usan esos; si no, el modelo sin fusionar.
    rutas = [R / "i2_bytes.csv"] if (R / "i2_bytes.csv").exists() else [R / "i2_bytes_analitico.csv"]
    for ruta in (r for r in rutas if r.exists()):
        for r in leer(ruta):
            if "bytes" in r:
                dram = float(r["bytes"])
                r["lts__t_bytes.sum"] = "0"
            else:
                dram = float(r["dram__bytes_read.sum"]) + float(r["dram__bytes_write.sum"])
            ops[_clave(r)] = float(r.get("ops") or 0)
            bytes_[_clave(r)] = (dram, float(r["lts__t_bytes.sum"]))
    filas = []
    for ruta in sorted(glob.glob(str(R / "e3_20261207_193*_b*.csv"))):
        g = defaultdict(list)
        for r in leer(ruta):
            g[("e3", int(r["batch"]), int(r["seq"]), r["mode"], r["backend"])].append(r)
        for k, rs in g.items():
            if k in bytes_:
                filas.append({"exp": "e3", "id": "/".join(map(str, k[1:])), "f16": int(rs[0]["flops"]), "f32": 0,
                              "dram": bytes_[k][0], "l2": bytes_[k][1], "ops": ops.get(k, 0),
                              "e": st.mean(float(r["joules"]) for r in rs),
                              "din": st.mean(float(r["dynamic_joules"]) for r in rs),
                              "t": st.mean(float(r["seconds"]) for r in rs)})
    for (s, t, p, a, l), v in E.items():
        k = ("bert", p, a, l)
        if s == 0 and k in bytes_:
            f = v["flops"] * l
            filas.append({"exp": "bert", "id": f"{p}/{a}/b{l}", "f16": f if p != "fp32" else 0,
                          "f32": f if p == "fp32" else 0, "dram": bytes_[k][0], "l2": bytes_[k][1], "ops": ops.get(k, 0),
                          "e": v["joules_run"], "din": v["din_run"], "t": v["s_run"]})
    return filas


def ajuste(filas, cols, y) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[f[c] for c in cols] for f in filas], float)
    Y = np.array([f[y] for f in filas], float)
    # Error relativo: las configuraciones van de 0.01 a 30 J; en absoluto las grandes
    # dominarían y las de lote 1 no pesarían. Cada fila se divide entre su medición.
    Xr, Yr = X / Y[:, None], np.ones_like(Y)
    # Escalar columnas para que NNLS no sufra con magnitudes de 1e9 a 1e13.
    s = Xr.max(axis=0)
    s[s == 0] = 1
    coef, _ = nnls(Xr / s, Yr)
    return coef / s, X @ (coef / s)


def modelo_fisico(E) -> None:
    filas = datos_modelo(E)
    if not filas:
        print("\n(sin bytes de ncu todavía)")
        return
    print(f"\n== Modelo físico: {len(filas)} configuraciones ({sum(f['exp'] == 'e3' for f in filas)} de E3, "
          f"{sum(f['exp'] == 'bert' for f in filas)} de bert-mini) ==")
    mape = lambda a, b: float(np.mean(np.abs(a - b) / b))
    variantes = [
        ("din ~ F16 + F32 + DRAM", ["f16", "f32", "dram"], "din"),
        ("din ~ F16 + F32 + DRAM + ops", ["f16", "f32", "dram", "ops"], "din"),
        ("din ~ F16 + F32 + L2", ["f16", "f32", "l2"], "din"),
        ("din ~ F16 + F32 (FIC)", ["f16", "f32"], "din"),
        ("total ~ F16 + F32 + DRAM + t", ["f16", "f32", "dram", "t"], "e"),
    ]
    for nombre, cols, y in variantes:
        if not all(any(f[c] for f in filas) for c in cols):
            continue  # p. ej. L2 sin ncu
        coef, pred = ajuste(filas, cols, y)
        Y = np.array([f[y] for f in filas])
        loo = []
        for i in range(len(filas)):
            c, _ = ajuste(filas[:i] + filas[i + 1:], cols, y)
            loo.append(sum(c[j] * filas[i][cols[j]] for j in range(len(cols))))
        unidades = {"f16": "pJ/FLOP", "f32": "pJ/FLOP", "dram": "pJ/B", "l2": "pJ/B", "t": "W", "ops": "µJ/op"}
        esc = {"t": 1, "ops": 1e6}
        txt = ", ".join(f"{c} {v * esc.get(c, 1e12):.3g} {unidades[c]}" for c, v in zip(cols, coef))
        print(f"{nombre:30} {txt}")
        print(f"{'':30} MAPE {mape(pred, Y):.1%} dentro, {mape(np.array(loo), Y):.1%} dejando uno fuera")
        for a, b in (("e3", "bert"), ("bert", "e3")):
            fa = [f for f in filas if f["exp"] == a]
            fb = [f for f in filas if f["exp"] == b]
            usadas = [c for c in cols if any(f[c] for f in fa)]
            if len(fa) < len(usadas) or not fb:
                continue
            c, _ = ajuste(fa, usadas, y)
            pb = np.array([sum(c[j] * f[usadas[j]] for j in range(len(usadas))) for f in fb])
            faltan = [c for c in cols if c not in usadas and any(f[c] for f in fb)]
            nota = f" (sin {', '.join(faltan)}: {a} no lo tiene)" if faltan else ""
            print(f"{'':30} ajustado en {a}, predice {b}: MAPE {mape(pb, np.array([f[y] for f in fb])):.1%}{nota}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-inf", type=float, default=1e6)
    args = p.parse_args()
    E = energia_bert()
    tabla_energia(E)
    jic(E, args.n_inf)
    modelo_fisico(E)


if __name__ == "__main__":
    main()
