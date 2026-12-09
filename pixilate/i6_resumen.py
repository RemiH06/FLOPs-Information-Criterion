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
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)


def corridas(carpeta: Path) -> pd.DataFrame:
    d = pd.read_csv(carpeta / "corridas.csv").drop_duplicates("corrida", keep="last")
    d["N"] = d["n_sin_emb"].astype(float)
    d["D"] = d["tokens_vistos"].astype(float)
    d["pasos"] = d["D"] / LOTE_TOKENS
    d["e_gpu"] = d["joules_gpu"]
    d["e_cpu"] = d["joules_cpu"].fillna(0.0)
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--i6", type=Path, default=I6)
    p.add_argument("--costo", choices=["total", "gpu", "dinamica"], default="total",
                   help="E_train para JIC: GPU + paquete del CPU, solo GPU o dinámica de GPU")
    p.add_argument("--presupuestos", type=float, nargs="*", default=[2e4, 5e4, 1e5, 2e5, 4e5, 7e5])
    a = p.parse_args()
    costo = {"total": "e_total", "gpu": "e_gpu", "dinamica": "e_dinamica"}[a.costo]
    c = corridas(a.i6)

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
