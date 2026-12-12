"""
I6 (c): elegir la arquitectura de un LLM por JIC sin entrenarla, en Aerilate, con lo medido en (a) y (b):

    python pixilate/i6_eleccion.py [--regimenes gen32x1 gen32x64 gen960x64] [--n-inf 0 1e6 1e8]

Tres predicciones, cada una de una medición distinta:
    r̂(N, D)   ley de la fase (a), ajustada con las 15 MHA (r̂ de validación final)
    E_train    e_flop·FLOPs + e_paso·pasos·capas (19 corridas, energía total GPU + paquete)
    e_inf      e_flop·FLOPs + e_byte·bytes + e_op·ops por token (9 arquitecturas de la fase b), con
               FLOPs, bytes y ops de una forma cerrada en la arquitectura ajustada a los conteos medidos

1. Formas cerradas de los conteos: error dejando una arquitectura fuera.
2. Cadena completa fuera de muestra sobre las 19 corridas medidas: cada una predicha sin ella
   (ley, E_train y conteos + e_inf), y la elección de JIC predicha contra la medida por régimen,
   N_inf y presupuesto.
3. Rejilla de arquitecturas no entrenadas: la elegida y la rival por régimen, N_inf y B, marcando
   lo que extrapola (N, D o capas fuera de lo medido). De aquí sale qué entrenar en la fase (d).
4. Fase (d): las 6 corridas que pidió (c) contra lo predicho con los modelos ajustados sin ellas;
   e_inf solo si hay una sesión de inferencia posterior a la de la fase (b).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import i6_llm as i6
from i6_resumen import FASE_D, I6, LOTE_TOKENS, ajustar_energia, ajustar_ley, corridas, inferencia, ley
from jic import Candidate, lower_convex_hull, shadow_price

pd.set_option("display.width", 200)
REGIMENES = ["prefill", "gen32x1", "gen32x16", "gen32x64", "gen960x16", "gen960x64"]


# --- arquitectura ---------------------------------------------------------------------------

def arquitectura(capas: int, d: int, kv: int) -> dict:
    c = i6.Corrida(capas, d, max(2, d // 64), kv, 1)
    kvdim = kv * d // c.cabezas
    n = capas * (2 * d * d + 2 * d * kvdim + 3 * d * c.intermedio) + (2 * capas + 1) * d
    return {"capas": capas, "d": d, "cabezas": c.cabezas, "kv": kv, "N": float(n),
            "flops_tok_train": i6.flops_por_token(c), "x_d": float(d), "x_ld": float(capas * d),
            "x_lkv": float(capas * kvdim), "x_l": float(capas)}


RASGOS = {"flops": ["N", "x_d", "x_ld"], "bytes": ["N", "x_d", "x_ld", "x_lkv"], "ops": ["x_l"]}


def ajustar_conteo(A: pd.DataFrame, y: np.ndarray, rasgos: list[str]) -> np.ndarray:
    X = np.column_stack([A[rasgos].to_numpy(float), np.ones(len(A))])
    return np.linalg.lstsq(X / y[:, None], np.ones_like(y), rcond=None)[0]   # error relativo


def conteo(A: pd.DataFrame, k: np.ndarray, rasgos: list[str]) -> np.ndarray:
    return np.column_stack([A[rasgos].to_numpy(float), np.ones(len(A))]) @ k


class Modelo:
    """Las tres predicciones ajustadas sobre un subconjunto (para dejar fuera lo que se predice)."""

    def __init__(self, runs: pd.DataFrame, inf: pd.DataFrame, regimenes: list[str]) -> None:
        mha = runs[runs.kv == runs.cabezas]
        self.ley = ajustar_ley(mha.N.to_numpy(), mha.D.to_numpy(), mha.r_val.to_numpy())
        Xe = np.column_stack([runs.flops, runs.pasos * runs.capas]).astype(float)
        self.k_train = ajustar_energia(Xe, runs.e_total.to_numpy(float))
        self.regimenes = regimenes
        arqs = inf.drop_duplicates(["capas", "d", "kv"])
        A = pd.DataFrame([arquitectura(a.capas, a.d, a.kv) for a in arqs.itertuples()])
        self.k_conteo = {}
        for reg in REGIMENES:
            sub = inf[inf.regimen == reg].set_index(["capas", "d", "kv"]).loc[list(zip(A.capas, A.d, A.kv))]
            for q, rs in RASGOS.items():
                self.k_conteo[(reg, q)] = ajustar_conteo(A, sub[q].to_numpy(float), rs)
        base = inf[inf.regimen.isin(REGIMENES)]
        X = (base[["flops", "bytes", "ops"]].to_numpy(float)) / base.tokens.to_numpy()[:, None]
        self.k_inf = ajustar_energia(X, base.total.to_numpy(float) / base.tokens.to_numpy())
        self.tokens = inf.drop_duplicates("regimen").set_index("regimen").tokens

    def r(self, A: pd.DataFrame, D) -> np.ndarray:
        return ley(self.ley, A.N.to_numpy(), np.asarray(D, float))

    def e_train(self, A: pd.DataFrame, D) -> np.ndarray:
        D = np.asarray(D, float)
        return self.k_train[0] * A.flops_tok_train.to_numpy() * D + self.k_train[1] * D / LOTE_TOKENS * A.capas.to_numpy()

    def conteos(self, A: pd.DataFrame, reg: str) -> np.ndarray:
        return np.column_stack([conteo(A, self.k_conteo[(reg, q)], RASGOS[q]) for q in ("flops", "bytes", "ops")])

    def e_inf(self, A: pd.DataFrame, reg: str) -> np.ndarray:
        return self.conteos(A, reg) @ self.k_inf / self.tokens[reg]


# --- 1. conteos -------------------------------------------------------------------------------

def seccion_conteos(inf: pd.DataFrame) -> None:
    arqs = inf.drop_duplicates(["capas", "d", "kv"])
    A = pd.DataFrame([arquitectura(a.capas, a.d, a.kv) for a in arqs.itertuples()])
    for reg in REGIMENES:
        sub = inf[inf.regimen == reg].set_index(["capas", "d", "kv"]).loc[list(zip(A.capas, A.d, A.kv))]
        partes = []
        for q, rs in RASGOS.items():
            y = sub[q].to_numpy(float)
            err = [conteo(A.iloc[[i]], ajustar_conteo(A.drop(index=i), np.delete(y, i), rs), rs)[0] / y[i] - 1
                   for i in range(len(A))]
            partes.append(f"{q} {np.max(np.abs(err)) * 100:5.1f} %")
        print(f"  {reg:10s} error máx dejando una fuera: " + "  ".join(partes))


# --- 2. cadena fuera de muestra -------------------------------------------------------------

def predicciones_fuera(runs: pd.DataFrame, inf: pd.DataFrame, regimenes: list[str]) -> pd.DataFrame:
    """Cada corrida predicha con los modelos ajustados sin ella y sin su arquitectura en la fase (b)."""
    filas = []
    for i, r in runs.iterrows():
        fuera = inf[~((inf.capas == r.capas) & (inf.d == r.d) & (inf.kv == r.kv))]
        m = Modelo(runs.drop(index=i), fuera, regimenes)
        A = pd.DataFrame([arquitectura(r.capas, r.d, r.kv)])
        fila = {"corrida": r.corrida, "r_pred": m.r(A, [r.D])[0], "et_pred": m.e_train(A, [r.D])[0]}
        for reg in regimenes:
            fila[f"ei_pred_{reg}"] = m.e_inf(A, reg)[0]
        filas.append(fila)
    return pd.DataFrame(filas)


def seccion_cadena(runs: pd.DataFrame, inf: pd.DataFrame, regimenes: list[str], n_infs: list[float]) -> None:
    p = predicciones_fuera(runs, inf, regimenes).set_index("corrida")
    medido = inf[inf.regimen.isin(regimenes)]
    e_inf = (medido.total / medido.tokens).groupby([medido.capas, medido.d, medido.kv, medido.regimen]).first()
    r = runs.set_index("corrida")
    print(f"  r̂: error medio {np.mean(np.abs(p.r_pred - r.r_val)):.4f} nats "
          f"(GQA: {np.mean(np.abs((p.r_pred - r.r_val)[r.kv < r.cabezas])):+.4f}, la ley solo ve su N menor)")
    print(f"  E_train: MAPE {np.mean(np.abs(p.et_pred / r.e_total - 1)) * 100:.1f} %")
    for reg in regimenes:
        real = np.array([e_inf[(a.capas, a.d, a.kv, reg)] for a in r.itertuples()])
        print(f"  e_inf {reg:10s}: MAPE {np.mean(np.abs(p[f'ei_pred_{reg}'] / real - 1)) * 100:.1f} % (arquitectura fuera)")
    print("\n  Elección de JIC con lo predicho contra lo medido (B en los cuantiles 10, 30, 50, 70 y 90 % del C medido):")
    coincide, total, filas = 0, 0, []
    for reg in regimenes:
        real = np.array([e_inf[(a.capas, a.d, a.kv, reg)] for a in r.itertuples()])
        for n in n_infs:
            Cm = r.e_total.to_numpy() + n * real
            Cp = p.et_pred.to_numpy() + n * p[f"ei_pred_{reg}"].to_numpy()
            med = [Candidate(k, v, c) for k, v, c in zip(r.index, r.r_val, Cm)]
            pre = [Candidate(k, v, c) for k, v, c in zip(r.index, p.r_pred, Cp)]
            for q in (0.1, 0.3, 0.5, 0.7, 0.9):
                B = float(np.quantile(Cm, q))
                if B < min(Cp):
                    continue
                em, ep = shadow_price(med, B).best_single, shadow_price(pre, B).best_single
                j = r.index.get_loc(ep.name)
                total += 1
                coincide += em.name == ep.name
                if em.name != ep.name:
                    filas.append({"regimen": reg, "N_inf": f"{n:.0e}", "B_kJ": round(B / 1e3, 1), "medido": em.name,
                                  "predicho": ep.name, "arrepentimiento": round(r.r_val.iloc[j] - em.risk, 4),
                                  "C_real/B": round(Cm[j] / B, 3)})
    print(f"  coinciden {coincide} de {total}")
    if filas:
        print(pd.DataFrame(filas).to_string(index=False))


# --- 3. rejilla no entrenada ----------------------------------------------------------------

def rejilla(todas_formas: bool) -> pd.DataFrame:
    """Por defecto solo formas con d/capas entre 32 y 64, las que midió la ley: a igual N la ley no
    distingue ancho de profundo y la energía (por paso·capa y por operación) premiaría lo más bajito."""
    filas = []
    for capas, d in itertools.product((4, 6, 8, 12), (128, 192, 256, 384, 512, 640, 768)):
        if not todas_formas and not 32 <= d / capas <= 64:
            continue
        h = max(2, d // 64)
        for kv in sorted({h, 2, 1}):
            if kv <= h and h % kv == 0:
                filas.append(arquitectura(capas, d, kv))
    return pd.DataFrame(filas)


def seccion_rejilla(m: Modelo, runs: pd.DataFrame, regimenes: list[str], n_infs: list[float],
                    todas_formas: bool = False) -> None:
    A = rejilla(todas_formas)
    Ds = np.array([25, 50, 75, 100, 150, 200, 300, 400]) * 1e6
    G = A.loc[A.index.repeat(len(Ds))].reset_index(drop=True)
    G["D"] = np.tile(Ds, len(A))
    G["r"] = m.r(G, G.D)
    G["et"] = m.e_train(G, G.D)
    G["nombre"] = [f"L{a.capas}-d{a.d}" + ("" if a.kv == a.cabezas else f"-kv{a.kv}") + f"-D{int(a.D / 1e6)}M"
                   for a in G.itertuples()]
    G["extrapola"] = [",".join(x for x, f in (("N", a.N > runs.N.max() * 1.05), ("D", a.D > runs.D.max()),
                                              ("L", a.capas > runs.capas.max()),
                                              ("forma", not 32 <= a.d / a.capas <= 64)) if f) for a in G.itertuples()]
    print(f"  {len(A)} arquitecturas × {len(Ds)} valores de D = {len(G)} candidatos")
    for reg in regimenes:
        ei = m.e_inf(A, reg)
        G["ei"] = np.repeat(ei, len(Ds))
        for n in n_infs:
            C = G.et + n * G.ei
            filas = []
            for B in np.quantile(C, [0.02, 0.05, 0.1, 0.2, 0.4]):
                ok = G[C <= B]
                if ok.empty:
                    continue
                orden = ok.sort_values("r")
                gana = orden.iloc[0]
                rival = orden[(orden.capas != gana.capas) | (orden.d != gana.d) | (orden.kv != gana.kv)].iloc[0]
                s = shadow_price([Candidate(a.nombre, a.r, c) for a, c in zip(G.itertuples(), C)], B)
                filas.append({"B_kJ": round(B / 1e3, 1), "elegida": gana.nombre, "r̂": round(gana.r, 4),
                              "extrap": gana.extrapola or "-", "rival": rival.nombre, "Δr̂ rival": round(rival.r - gana.r, 4),
                              "μ nats/MJ": round(s.mu * 1e6, 3)})
            print(f"\n  régimen {reg}, N_inf {n:.0e}:")
            print(pd.DataFrame(filas).to_string(index=False))


# --- 4. fase (d) ------------------------------------------------------------------------------

def seccion_validacion(m: Modelo, todas: pd.DataFrame, inf_d: pd.DataFrame | None, n_infs: list[float]) -> None:
    n = todas[todas.corrida.isin(FASE_D)].reset_index(drop=True)
    A = pd.DataFrame([arquitectura(a.capas, a.d, a.kv) for a in n.itertuples()])
    t = pd.DataFrame({"corrida": n.corrida, "N_M": n.N / 1e6, "r_pred": m.r(A, n.D), "r_med": n.r_val,
                      "E_pred_kJ": m.e_train(A, n.D) / 1e3, "E_med_kJ": n.e_total / 1e3})
    t["dr"] = t.r_med - t.r_pred
    t["dE_%"] = (t.E_med_kJ / t.E_pred_kJ - 1) * 100
    print(t.round(4).to_string(index=False))
    print(f"  r̂: error medio {t.dr.abs().mean():.4f}, máx {t.dr.abs().max():.4f}, sesgo {t.dr.mean():+.4f} nats; "
          f"E_train: MAPE {t['dE_%'].abs().mean():.1f} %, máx {t['dE_%'].abs().max():.1f} %")

    mha = todas[todas.kv == todas.cabezas].reset_index(drop=True)
    alfas = [ajustar_ley(*(np.delete(mha[q].to_numpy(), i) for q in ("N", "D", "r_val")))[2] for i in range(len(mha))]
    k = ajustar_ley(mha.N.to_numpy(), mha.D.to_numpy(), mha.r_val.to_numpy())
    print(f"  ley con las {len(mha)} MHA: E {k[0]:.3f}, α {k[2]:.3f} (quitando una corrida, {min(alfas):.3f} a "
          f"{max(alfas):.3f}), β {k[4]:.3f}; antes α {m.ley[2]:.3f}, β {m.ley[4]:.3f}")

    print("\n  Pares con los mismos tokens (Δ = primera − segunda):")
    ix = todas.set_index("corrida")
    for a, b in (("L8-d384-h6-kv2-D200M", "L8-d384-h6-D200M"), ("L8-d512-h8-kv1-D200M", "L8-d512-h8-D200M"),
                 ("L4-d256-h4-D200M", "L8-d256-h4-D200M")):
        print(f"    {a} contra {b}: Δr̂ {ix.r_val[a] - ix.r_val[b]:+.4f}, E_train {ix.e_total[a] / ix.e_total[b] - 1:+.1%}")

    cand = [Candidate(a.corrida, a.r_val, a.e_total) for a in todas.itertuples()]
    print(f"\n  Envolvente de las {len(cand)} con N_inf = 0 (r̂, kJ):")
    for h in lower_convex_hull(cand):
        print(f"    {h.name:22s} {h.risk:.4f} {h.cost_joules / 1e3:8.1f}{'  (d)' if h.name in FASE_D else ''}")
    for B in (91.0e3, 92.0e3, 186.0e3, 195.0e3, 203.0e3):
        g = shadow_price(cand, B).best_single
        print(f"    B = {B / 1e3:5.0f} kJ: {g.name} ({g.risk:.4f}, {g.cost_joules / 1e3:.1f} kJ)")

    if inf_d is None:
        print("\n  e_inf: sin sesión de inferencia posterior a la fase (b)")
        return
    ei = (inf_d.total / inf_d.tokens).groupby([inf_d.capas, inf_d.d, inf_d.kv, inf_d.regimen]).first()
    nuevas = n.drop_duplicates(["capas", "d", "kv"])
    nuevas = nuevas[~nuevas.corrida.isin(["L8-d384-h6-kv2-D200M", "L8-d512-h8-kv1-D200M"])]  # ya medidas en (b)
    An = pd.DataFrame([arquitectura(a.capas, a.d, a.kv) for a in nuevas.itertuples()])
    print("\n  e_inf total de las arquitecturas nuevas, mJ por token (predicho/medido):")
    for reg in REGIMENES:
        med = np.array([ei[(a.capas, a.d, a.kv, reg)] for a in nuevas.itertuples()])
        pre = m.e_inf(An, reg)
        print(f"    {reg:10s} MAPE {np.mean(np.abs(pre / med - 1)) * 100:5.1f} %  "
              + "  ".join(f"{c} {p * 1e3:.2f}/{x * 1e3:.2f}" for c, p, x in zip(nuevas.corrida, pre, med)))
    for reg in m.regimenes:
        print(f"  envolvente medida, régimen {reg}:")
        for x in n_infs:
            C = [Candidate(a.corrida, a.r_val, a.e_total + x * ei[(a.capas, a.d, a.kv, reg)]) for a in todas.itertuples()]
            print(f"    N_inf {x:.0e}: {[h.name for h in lower_convex_hull(C)]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--i6", type=Path, default=I6)
    p.add_argument("--regimenes", nargs="*", default=["gen32x1", "gen32x64", "gen960x64"])
    p.add_argument("--n-inf", type=float, nargs="*", default=[0, 1e6, 1e8])
    p.add_argument("--todas-formas", action="store_true", help="incluye d/capas fuera de 32 a 64")
    p.add_argument("--sin-cadena", action="store_true", help="omite la sección 2 (la más lenta)")
    a = p.parse_args()
    todas = corridas(a.i6)
    runs = todas[~todas.corrida.isin(FASE_D)].reset_index(drop=True)
    inf = inferencia(a.i6)
    inf = inf[~inf.regimen.str.startswith(("dec", "pre9"))]

    print("== 1. Conteos como forma cerrada de la arquitectura ==")
    seccion_conteos(inf)
    if not a.sin_cadena:
        print("\n== 2. Cadena completa fuera de muestra sobre las corridas medidas ==")
        seccion_cadena(runs, inf, a.regimenes, a.n_inf)
    m = Modelo(runs, inf, a.regimenes)
    print(f"\n== 3. Rejilla sin entrenar ==\n  E_train: {m.k_train[0] * 1e12:.2f} pJ/FLOP + {m.k_train[1]:.2f} J por paso·capa;"
          f" e_inf: {m.k_inf[0] * 1e12:.2f} pJ/FLOP, {m.k_inf[1] * 1e12:.1f} pJ/B, {m.k_inf[2] * 1e3:.2f} mJ/op (GPU + paquete)")
    seccion_rejilla(m, runs, a.regimenes, a.n_inf, a.todas_formas)
    if len(todas) > len(runs):
        print("\n== 4. Fase (d): predicho contra medido ==")
        hay = len(list(a.i6.glob("inferencia_*.csv"))) > 1
        seccion_validacion(m, todas, inferencia(a.i6, -1) if hay else None, a.n_inf)


if __name__ == "__main__":
    main()
