"""
Resumen de la fase (a) de I6 en Aerilate, con lo que `i6_llm.py` dejó en `resultados/i6/`:

    python pixilate/i6_resumen.py [--costo total|gpu|dinamica] [--presupuestos 5e4 2e5 7e5]

1. Las corridas: N, D, FLOPs, E_train (GPU, CPU, dinámica de GPU), GFLOP/J, r̂.
2. Ley r̂(N, D) = E + A/N^α + B/D^β (Hoffmann et al. 2022) con el r̂ de validación final:
   error dejando una fuera y extrapolando a la corrida más grande.
3. E_train: FLOPs solos contra FLOPs + pasos·capas (lanzamiento de kernels), NNLS sobre
   error relativo, con error dejando una fuera.
4. r̂ de validación contra r̂ precuencial (longitud de código de I3): diferencia y rangos.
5. JIC sobre las 15: envolvente en Joules contra envolvente en FLOPs, intervalos de μ y
   precio sombra con varios presupuestos.
6. Elección predicha (ley + modelo de energía, sin entrenar) contra la medida, por presupuesto.

Los puntos intermedios de validación no entran a la ley: con el coseno, el r̂ al 50 % de
una corrida de 200M no es el de una corrida de 100M (la tasa aún no baja).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, nnls
from scipy.stats import spearmanr

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from jic import Candidate, lower_convex_hull, mu_ranges, shadow_price  # noqa: E402

I6 = RAIZ / "pixilate" / "resultados" / "i6"
LOTE_TOKENS = 128 * 256
# La validación de la fase (c): fuera de la ley y de los modelos de energía que la predijeron.
FASE_D = ("L4-d256-h4-kv2-D100M", "L4-d256-h4-D200M", "L6-d384-h6-kv2-D100M", "L8-d384-h6-kv2-D200M",
          "L8-d512-h8-kv1-D200M", "L12-d768-h12-D200M")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)


def corridas(carpeta: Path) -> pd.DataFrame:
    d = pd.read_csv(carpeta / "corridas.csv").drop_duplicates("corrida", keep="last")
    d["N"] = d["n_sin_emb"].astype(float)
    d["D"] = d["tokens_vistos"].astype(float)
    d["pasos"] = d["D"] / LOTE_TOKENS
    d["e_gpu"] = d["joules_gpu"]
    # El lector del CPU pierde un tramo si una muestra llega tarde (L12-d768: 8,788 de 9,388 s): se escala por tiempo.
    d["e_cpu"] = (d["joules_cpu"] * d["seconds_gpu"] / d["seconds_cpu"]).fillna(0.0)
    d["e_total"] = d["e_gpu"] + d["e_cpu"]
    d["e_dinamica"] = d["dynamic_gpu"]
    d["gflop_j"] = d["flops"] / d["e_gpu"] / 1e9
    d["min"] = d["seconds_gpu"] / 60
    return d.sort_values("flops").reset_index(drop=True)


# --- 2. ley de escala ------------------------------------------------------------

def ajustar_ley(N: np.ndarray, D: np.ndarray, r: np.ndarray) -> np.ndarray:
    """θ = (E, log A, α, log B, β). Varios arranques; mínimos cuadrados en r̂."""

    def res(t):
        E, la, a, lb, b = t
        return E + np.exp(la - a * np.log(N)) + np.exp(lb - b * np.log(D)) - r

    mejor = None
    for a0 in (0.2, 0.35, 0.5):
        for b0 in (0.2, 0.35, 0.5):
            t0 = [min(r) * 0.7, np.log(5) + a0 * np.log(np.median(N)), a0,
                  np.log(5) + b0 * np.log(np.median(D)), b0]
            s = least_squares(res, t0, bounds=([0, -20, 0.01, -20, 0.01], [min(r), 60, 2, 60, 2]))
            if mejor is None or s.cost < mejor.cost:
                mejor = s
    return mejor.x


def ley(t: np.ndarray, N, D):
    E, la, a, lb, b = t
    return E + np.exp(la - a * np.log(N)) + np.exp(lb - b * np.log(D))


def seccion_ley(c: pd.DataFrame) -> np.ndarray:
    N, D, r = c["N"].to_numpy(), c["D"].to_numpy(), c["r_val"].to_numpy()
    t = ajustar_ley(N, D, r)
    E, la, a, lb, b = t
    print(f"r̂(N, D) = {E:.3f} + {np.exp(la):.3g}/N^{a:.3f} + {np.exp(lb):.3g}/D^{b:.3f}")
    ajuste = ley(t, N, D)
    print(f"en muestra: error máx {np.max(np.abs(ajuste - r)):.4f} nats, RMSE {np.sqrt(np.mean((ajuste - r) ** 2)):.4f}")

    loo = np.array([ley(ajustar_ley(np.delete(N, i), np.delete(D, i), np.delete(r, i)), N[i], D[i])
                    for i in range(len(r))])
    print(f"dejando una fuera: error medio {np.mean(np.abs(loo - r)):.4f}, máx {np.max(np.abs(loo - r)):.4f} nats")
    i = int(np.argmax(N * D))
    print(f"extrapolación a {c['corrida'][i]} (sin ella): predicho {loo[i]:.4f}, medido {r[i]:.4f}")
    # a y b deciden el reparto óptimo: con C ∝ N·D, N* ∝ C^(b/(a+b)), D* ∝ C^(a/(a+b))
    print(f"con costo ∝ N·D: N* ∝ C^{b / (a + b):.2f}, D* ∝ C^{a / (a + b):.2f} (Chinchilla: ~0.5 y 0.5)")
    print(pd.DataFrame({"corrida": c["corrida"], "r_val": r, "ajuste": ajuste, "loo": loo,
                        "err_loo": loo - r}).round(4).to_string(index=False))
    return t


# --- 3. modelo de energía -----------------------------------------------------------

def columnas_energia(df: pd.DataFrame, forma: str) -> np.ndarray:
    if forma == "flops":
        return df[["flops"]].to_numpy(float)
    return np.column_stack([df["flops"], df["pasos"] * df["capas"]]).astype(float)


def ajustar_energia(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """NNLS sobre error relativo: cada fila dividida entre su y."""
    w = 1 / y
    return nnls(X * w[:, None], np.ones_like(y))[0]


def seccion_energia(c: pd.DataFrame, costo: str) -> dict[str, np.ndarray]:
    coef = {}
    for col in ("e_gpu", "e_dinamica", "e_total"):
        y = c[col].to_numpy(float)
        for forma in ("flops", "flops+pasos"):
            X = columnas_energia(c, forma)
            k = ajustar_energia(X, y)
            mape = np.mean(np.abs(X @ k / y - 1)) * 100
            loo = np.array([columnas_energia(c.iloc[[i]], forma) @ ajustar_energia(np.delete(X, i, 0), np.delete(y, i))
                            for i in range(len(y))]).ravel()
            mape_loo = np.mean(np.abs(loo / y - 1)) * 100
            txt = f"{k[0] * 1e12:.2f} pJ/FLOP" + (f", {k[1]:.3f} J por paso·capa" if len(k) > 1 else "")
            print(f"{col:11s} {forma:12s} MAPE {mape:5.1f} % (dejando una fuera {mape_loo:5.1f} %)  {txt}")
            coef[(col, forma)] = k
    return coef


def energia_predicha(k: np.ndarray, flops, pasos_capas):
    return k[0] * flops + (k[1] * pasos_capas if len(k) > 1 else 0.0)


# --- 5. JIC ---------------------------------------------------------------------------

def candidatos(c: pd.DataFrame, columna: str) -> list[Candidate]:
    return [Candidate(n, r, e) for n, r, e in zip(c["corrida"], c["r_val"], c[columna])]


def seccion_jic(c: pd.DataFrame, costo: str, presupuestos: list[float]) -> None:
    cj = candidatos(c, costo)
    cf = candidatos(c, "flops")
    hj = [h.name for h in lower_convex_hull(cj)]
    hf = [h.name for h in lower_convex_hull(cf)]
    print(f"envolvente en Joules ({costo}): {hj}")
    print(f"envolvente en FLOPs:          {hf}")
    print("solo en una:", sorted(set(hj) ^ set(hf)) or "ninguna")
    orden_j = c.sort_values(costo)["corrida"].tolist()
    orden_f = c.sort_values("flops")["corrida"].tolist()
    print(f"orden por costo idéntico en J y en FLOPs: {orden_j == orden_f}")
    print("\nintervalos de μ (nats/token por kJ):")
    for m in mu_ranges(cj):
        print(f"  {m.candidate.name:20s} {m.mu_low * 1e3:9.5f} a {m.mu_high * 1e3:9.5f}")
    print("\nprecio sombra:")
    for B in presupuestos:
        if B < min(x.cost_joules for x in cj):
            print(f"  B = {B:.3g} J: ningún candidato cabe")
            continue
        s = shadow_price(cj, B)
        mezcla = ", ".join(f"{n} {w:.2f}" for n, w in zip(s.names, s.weights) if w > 1e-6)
        print(f"  B = {B:.3g} J: μ = {s.mu * 1e3:.5f} nats/kJ, único {s.best_single.name} "
              f"(r̂ {s.best_single.risk:.4f}), LP {s.lp_value:.4f} [{mezcla}], brecha {s.duality_gap:.4f}")


# --- 6. predicho contra medido -------------------------------------------------------

def seccion_sin_entrenar(c: pd.DataFrame, costo: str, presupuestos: list[float]) -> None:
    """Cada corrida predicha con la ley y el modelo de energía ajustados sin ella: ¿JIC elige igual?"""
    N, D, r = c["N"].to_numpy(), c["D"].to_numpy(), c["r_val"].to_numpy()
    X = columnas_energia(c, "flops+pasos")
    y = c[costo].to_numpy(float)
    r_pred = np.array([ley(ajustar_ley(np.delete(N, i), np.delete(D, i), np.delete(r, i)), N[i], D[i])
                       for i in range(len(r))])
    e_pred = np.array([X[i] @ ajustar_energia(np.delete(X, i, 0), np.delete(y, i)) for i in range(len(y))])
    medidos = candidatos(c, costo)
    predichos = [Candidate(n, rp, ep) for n, rp, ep in zip(c["corrida"], r_pred, e_pred)]
    print(f"envolvente medida:   {[h.name for h in lower_convex_hull(medidos)]}")
    print(f"envolvente predicha: {[h.name for h in lower_convex_hull(predichos)]}")
    filas, aciertos = [], 0
    for B in presupuestos:
        if B < min(min(x.cost_joules for x in medidos), min(x.cost_joules for x in predichos)):
            continue
        m, p = shadow_price(medidos, B).best_single, shadow_price(predichos, B).best_single
        # costo y r̂ reales de lo que se habría elegido con la predicción
        real = c.set_index("corrida").loc[p.name]
        aciertos += m.name == p.name
        filas.append({"B_J": f"{B:.3g}", "medido": m.name, "r_med": round(m.risk, 4),
                      "predicho": p.name, "r_real_pred": round(real["r_val"], 4),
                      "cabe": real[costo] <= B, "arrepentimiento": round(real["r_val"] - m.risk, 4)})
    print(pd.DataFrame(filas).to_string(index=False))
    print(f"coinciden {aciertos} de {len(filas)}; arrepentimiento = r̂ real de lo predicho − r̂ de lo medido")


def seccion_prediccion(c: pd.DataFrame, t: np.ndarray, k: np.ndarray, costo: str,
                       presupuestos: list[float]) -> None:
    """Por cada tamaño (arquitectura), el D que agota B según el modelo de energía y su r̂ según la ley."""
    tam = c.drop_duplicates(["capas", "d"])[["capas", "d", "N", "flops", "D"]].copy()
    tam["flops_tok"] = tam["flops"] / tam["D"]
    cj = candidatos(c, costo)
    filas = []
    for B in presupuestos:
        # E = k0·f·D + k1·capas·D/LOTE  →  D = B / (k0·f + k1·capas/LOTE)
        por_tok = k[0] * tam["flops_tok"] + (k[1] * tam["capas"] / LOTE_TOKENS if len(k) > 1 else 0)
        D = B / por_tok
        r = ley(t, tam["N"].to_numpy(), D.to_numpy())
        i = int(np.argmin(r))
        medida = shadow_price(cj, B).best_single if B >= min(x.cost_joules for x in cj) else None
        filas.append({
            "B_J": f"{B:.3g}",
            "predicho": f"L{tam['capas'].iloc[i]}-d{tam['d'].iloc[i]}",
            "D_pred_M": round(D.iloc[i] / 1e6, 1),
            "D/N": round(D.iloc[i] / tam["N"].iloc[i], 1),
            "r_pred": round(r[i], 4),
            "medido": medida.name if medida else "-",
            "r_medido": round(medida.risk, 4) if medida else np.nan,
        })
    print(pd.DataFrame(filas).to_string(index=False))
    print("predicho: el tamaño de menor r̂ predicho entrenado con todo B; medido: el mejor de las 15 que cabe.")


# --- 7. fase (b): e_inf, GQA y JIC con N_inf ---------------------------------------------

I2_COEF = (6.0e-12, 517e-12, 1.7e-3)   # bf16 J/FLOP, J/B, J/op de I2 (54 configuraciones, solo GPU)


def inferencia(carpeta: Path, cual: int = 0) -> pd.DataFrame | None:
    """`cual`: 0 es la sesión de la fase (b); -1, la más reciente."""
    archivos = sorted(carpeta.glob("inferencia_*.csv"))
    if not archivos:
        return None
    e = pd.read_csv(archivos[cual])
    e["total"] = e["joules_gpu"] + e["joules_cpu"].fillna(0)
    e["din"] = e["dynamic_gpu"] + e["dynamic_cpu"].fillna(0)
    g = e.groupby(["corrida", "capas", "d", "cabezas", "kv", "regimen"])
    t = g.agg(tokens=("tokens", "first"), flops=("flops", "first"), bytes=("bytes", "first"), ops=("ops", "first"),
              mem=("mem_pico_gb", "first"), gpu=("joules_gpu", "mean"), total=("total", "mean"), din=("din", "mean"),
              cv=("total", lambda x: x.std() / x.mean())).reset_index()
    # decodificación pura: gen − pre del mismo (P, b); los dos están por token generado
    dec = []
    for (cor, reg), fila in t.set_index(["corrida", "regimen"]).iterrows():
        if reg.startswith("pre") and reg != "prefill":
            gen = t[(t.corrida == cor) & (t.regimen == "gen" + reg[3:])].iloc[0]
            d = gen.copy()
            d["regimen"] = "dec" + reg[3:]
            for k in ("flops", "bytes", "ops", "gpu", "total", "din"):
                d[k] = gen[k] - fila[k]
            dec.append(d)
    return pd.concat([t, pd.DataFrame(dec)], ignore_index=True)


def seccion_inferencia(t: pd.DataFrame, c: pd.DataFrame, regimen_jic: list[str]) -> None:
    pt = t.copy()
    for k in ("flops", "bytes", "ops", "gpu", "total", "din"):
        pt[k] = pt[k] / pt["tokens"]
    print("e_inf total (GPU + paquete) en mJ por token; CV máx entre repeticiones "
          f"{t['cv'].max() * 100:.1f} %, mediana {t['cv'].median() * 100:.1f} %")
    tabla = pt.pivot(index="corrida", columns="regimen", values="total") * 1e3
    orden = ["prefill", "gen32x1", "gen32x16", "gen32x64", "pre960x16", "gen960x16", "dec960x16",
             "pre960x64", "gen960x64", "dec960x64"]
    print(tabla[[r for r in orden if r in tabla]].round(2).to_string())

    print("\nGQA contra MHA del mismo tamaño (razón kv/MHA por token: FLOPs, bytes, J total):")
    for d in sorted(pt.loc[pt.kv < pt.cabezas, "d"].unique()):
        mha = pt[(pt.d == d) & (pt.kv == pt.cabezas)].set_index("regimen")
        for kv in sorted(pt.loc[(pt.d == d) & (pt.kv < pt.cabezas), "kv"].unique()):
            g = pt[(pt.d == d) & (pt.kv == kv)].set_index("regimen")
            partes = [f"{r} {g.flops[r] / mha.flops[r]:.2f}/{g.bytes[r] / mha.bytes[r]:.2f}/{g.total[r] / mha.total[r]:.2f}"
                      for r in ("prefill", "gen32x1", "gen32x64", "dec960x16", "dec960x64")]
            print(f"  d{d} kv{kv}: " + "  ".join(partes))
    gq = c[c.kv < c.cabezas]
    if len(gq):
        print("\nr̂ y E_train de GQA contra su MHA de 75M (otra sesión de medición, la de la fase (a)):")
        for _, r in gq.iterrows():
            m = c[(c.d == r.d) & (c.kv == c.cabezas) & (c.tokens == r.tokens)].iloc[0]
            print(f"  {r.corrida:22s} Δr̂ {r.r_val - m.r_val:+.4f} nats, E_train GPU {r.e_gpu / m.e_gpu - 1:+.1%}, "
                  f"total {r.e_total / m.e_total - 1:+.1%}, N {r.N / m.N - 1:+.1%}")

    print("\nModelo físico de e_inf de GPU por token (NNLS, error relativo; fuera de muestra: dejando un tamaño fuera):")
    base = pt[~pt.regimen.str.startswith("dec")].reset_index(drop=True)
    y = base["gpu"].to_numpy(float)
    i2 = base[["flops", "bytes", "ops"]].to_numpy(float) @ np.array(I2_COEF)
    print(f"  coeficientes de I2 sin reajustar: MAPE {np.mean(np.abs(i2 / y - 1)) * 100:.0f} %")
    for cols in (["flops"], ["flops", "bytes"], ["flops", "bytes", "ops"]):
        X = base[cols].to_numpy(float)
        k = ajustar_energia(X, y)
        pred = np.empty_like(y)
        for cor in base.corrida.unique():
            fuera = (base.corrida == cor).to_numpy()
            pred[fuera] = X[fuera] @ ajustar_energia(X[~fuera], y[~fuera])
        unid = {"flops": ("pJ/FLOP", 1e12), "bytes": ("pJ/B", 1e12), "ops": ("mJ/op", 1e3)}
        txt = ", ".join(f"{k[i] * unid[col][1]:.2f} {unid[col][0]}" for i, col in enumerate(cols))
        print(f"  {'+'.join(cols):17s} MAPE {np.mean(np.abs(X @ k / y - 1)) * 100:5.1f} % "
              f"(fuera {np.mean(np.abs(pred / y - 1)) * 100:5.1f} %)  {txt}")

    print("\nJIC con C = E_train + N_inf·e_inf (energía total; e_inf de la arquitectura medida):")
    for reg in regimen_jic:
        e_inf = pt[pt.regimen == reg].set_index(["capas", "d", "kv"])["total"]
        cs = c[c.set_index(["capas", "d", "kv"]).index.isin(e_inf.index)]
        ei = e_inf.loc[list(zip(cs.capas, cs.d, cs.kv))].to_numpy()
        print(f"  régimen {reg}:")
        for n in (0, 1e6, 1e7, 1e8, 1e9):
            cand = [Candidate(nom, r, et + n * e) for nom, r, et, e in zip(cs.corrida, cs.r_val, cs.e_total, ei)]
            print(f"    N_inf {n:7.0e}: {[h.name for h in lower_convex_hull(cand)]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--i6", type=Path, default=I6)
    p.add_argument("--costo", choices=["total", "gpu", "dinamica"], default="total",
                   help="E_train para JIC: GPU + paquete del CPU, solo GPU o dinámica de GPU")
    p.add_argument("--presupuestos", type=float, nargs="*", default=[2e4, 5e4, 1e5, 2e5, 4e5, 7e5])
    p.add_argument("--solo-b", action="store_true", help="solo la sección 7 (fase b)")
    p.add_argument("--con-d", action="store_true", help="suma las corridas de la fase (d); sin esto, fases (a) y (b)")
    p.add_argument("--regimen-jic", nargs="*", default=["gen32x1", "gen32x64", "gen960x64"])
    a = p.parse_args()
    costo = {"total": "e_total", "gpu": "e_gpu", "dinamica": "e_dinamica"}[a.costo]
    todas = corridas(a.i6)
    if not a.con_d:
        todas = todas[~todas.corrida.isin(FASE_D)].reset_index(drop=True)
    c = todas[todas.kv == todas.cabezas].reset_index(drop=True)  # la ley y la fase (a) son MHA

    t = inferencia(a.i6)
    if t is not None:
        print("== 7. Fase (b): e_inf, GQA y JIC con N_inf ==")
        seccion_inferencia(t, todas, a.regimen_jic)
        print()
    if a.solo_b:
        return

    print("== 1. Corridas ==")
    t1 = c[["corrida", "N", "D", "flops", "e_gpu", "e_cpu", "e_dinamica", "gflop_j", "min", "r_val", "r_preq"]].copy()
    t1["N"] = (t1["N"] / 1e6).round(2)
    t1["D"] = (t1["D"] / 1e6).round(0)
    t1["D/N"] = (c["D"] / c["N"]).round(0)
    t1["cpu/gpu"] = (c["e_cpu"] / c["e_gpu"]).round(2)
    for col in ("e_gpu", "e_cpu", "e_dinamica"):
        t1[col] = (t1[col] / 1e3).round(1)
    t1 = t1.rename(columns={"N": "N_M", "D": "D_M", "e_gpu": "gpu_kJ", "e_cpu": "cpu_kJ", "e_dinamica": "din_kJ"})
    print(t1.round(4).to_string(index=False))
    print(f"P_idle de GPU: {c['p_idle_gpu'].min():.1f} a {c['p_idle_gpu'].max():.1f} W")

    print("\n== 2. Ley de escala con r̂ de validación ==")
    t = seccion_ley(c)

    print("\n== 3. Modelo de E_train ==")
    coef = seccion_energia(c, costo)

    print("\n== 4. r̂ de validación contra r̂ precuencial ==")
    dif = c["r_preq"] - c["r_val"]
    print(f"r̂_preq − r̂_val: {dif.min():.3f} a {dif.max():.3f} nats/token (mayor con menos tokens)")
    print(f"Spearman entre rangos: {spearmanr(c['r_val'], c['r_preq']).statistic:.3f}")
    for D, g in c.groupby("tokens"):
        print(f"  D = {D / 1e6:.0f}M: mejor por val {g.loc[g['r_val'].idxmin(), 'corrida']}, "
              f"por preq {g.loc[g['r_preq'].idxmin(), 'corrida']}")
    cv, cp = candidatos(c, costo), [Candidate(n, r, e) for n, r, e in zip(c["corrida"], c["r_preq"], c[costo])]
    print(f"envolvente con val:  {[h.name for h in lower_convex_hull(cv)]}")
    print(f"envolvente con preq: {[h.name for h in lower_convex_hull(cp)]}")

    print(f"\n== 5. JIC sobre las {len(c)} corridas (N_inf = 0) ==")
    seccion_jic(c, costo, a.presupuestos)

    print("\n== 6a. Elección sin entrenar: cada corrida predicha dejándola fuera ==")
    seccion_sin_entrenar(c, costo, a.presupuestos)

    print("\n== 6b. Óptimo continuo en D por tamaño (qué entrenar después) ==")
    seccion_prediccion(c, t, coef[(costo, "flops+pasos")], costo, a.presupuestos)


if __name__ == "__main__":
    main()
