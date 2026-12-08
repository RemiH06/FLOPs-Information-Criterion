"""
Resumen de I5 en Aerilate, con lo que `i5_llm.py` dejó en `resultados/i5/`:

    python pixilate/i5_resumen.py [--lote-servicio 16] [--presupuesto 2e5]

1. E_train de cada LoRA.
2. r̂ en nats por token (validación y prueba) de los 18 candidatos.
3. e_inf por token: prefill, decodificación con lote 1 y 16; FLOPs por token.
4. JIC: envolvente con varios N_inf, ruta con presupuesto fijo, empates con EE pareado
   y la prueba de los elegidos.
5. El modelo físico de I2 (ajustado con E3 y bert-mini) predice los LLMs fuera de muestra.
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "pixilate"))
from jic import (  # noqa: E402
    LifecycleCandidate,
    budget_route,
    cheapest_tied,
    jic_ties,
    lower_convex_hull,
    shadow_price,
)

I5 = RAIZ / "pixilate" / "resultados" / "i5"
pd.set_option("display.width", 160)


def ajustes() -> pd.DataFrame:
    a = pd.concat([pd.read_csv(r) for r in sorted(glob.glob(str(I5 / "ajuste_*.csv")))])
    a["adaptacion"] = "lora" + a["n_resenas"].astype(str)
    return a.set_index(["modelo", "adaptacion"])


def riesgos() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla de r̂ por candidato y corte, y la matriz (reseñas × candidatos) de deviance de validación."""
    r = pd.read_csv(I5 / "riesgo.csv")
    tabla = r.groupby(["candidato", "modelo", "adaptacion", "cuant", "corte"])[["nll", "tokens"]].sum()
    tabla["r"] = tabla["nll"] / tabla["tokens"]
    tabla = tabla["r"].unstack("corte").reset_index()
    val = r[r["corte"] == "val"]
    n = val.pivot(index="resena", columns="candidato", values="tokens")
    assert (n.nunique(axis=1) == 1).all(), "los candidatos deben compartir tokenizador y textos"
    nll = val.pivot(index="resena", columns="candidato", values="nll")
    # Deviance por reseña escalada para que su media sea Σnll/Σtokens (r̂ por token):
    # el EE pareado entre reseñas es el del estimador de razón con denominador común.
    dev = nll * len(nll) / n.iloc[:, 0].sum()
    return tabla, dev


def energias() -> pd.DataFrame:
    filas = []
    for ruta in sorted(glob.glob(str(I5 / "energia_*.csv"))):
        e = pd.read_csv(ruta)
        e["sesion"] = Path(ruta).stem
        filas.append(e)
    e = pd.concat(filas)
    e["j_tok"] = e["joules"] / e["tokens"]
    e["din_tok"] = e["dynamic_joules"] / e["tokens"]
    g = e.groupby(["sesion", "modelo", "cuant", "atencion", "regimen"])
    out = g.agg(j_tok=("j_tok", "mean"), din_tok=("din_tok", "mean"), watts=("watts", "mean"),
                s_tok=("seconds", "mean"), tokens=("tokens", "first"), flops=("flops", "first"),
                bytes=("bytes", "first"), ops=("ops", "first"), joules=("joules", "mean"),
                din=("dynamic_joules", "mean"), seconds=("seconds", "mean"), p_idle=("p_idle_end", "first"))
    out["cv"] = g["j_tok"].std() / out["j_tok"]
    out["cv_din"] = g["din_tok"].std() / out["din_tok"]
    out["s_tok"] /= out["tokens"]
    out["gflop_tok"] = out["flops"] / out["tokens"] / 1e9
    return out.reset_index()


def candidatos(tabla, E, A, regimen: str, dinamica: bool = False) -> list[LifecycleCandidate]:
    """e_inf = energía por token generado en el régimen dado; sesión más reciente; atención sdpa."""
    ses = E["sesion"].max()
    col = "din_tok" if dinamica else "j_tok"
    e = E[(E["sesion"] == ses) & (E["atencion"] == "sdpa") & (E["regimen"] == regimen)]
    e_inf = e.set_index(["modelo", "cuant"])[col]
    out = []
    for _, r in tabla.iterrows():
        e_tr = 0.0 if r["adaptacion"] == "base" else float(A.loc[(r["modelo"], r["adaptacion"]),
                                                                    "dynamic_joules" if dinamica else "joules"])
        out.append(LifecycleCandidate(r["candidato"], float(r["val"]), e_tr, float(e_inf[(r["modelo"], r["cuant"])])))
    return out


def seccion(t: str) -> None:
    print(f"\n== {t} ==")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--regimen", default="decod16", choices=["decod1", "decod16", "prefill"])
    p.add_argument("--presupuesto", type=float, default=None, help="B de vida en J (default: mediana de E_train × 10)")
    p.add_argument("--n-mu", type=float, nargs="+", default=[1e6, 2e6, 3e6], help="N_inf para μ y empates")
    args = p.parse_args()

    A = ajustes()
    seccion("1. Ajuste LoRA (E_train)")
    print(A[["tokens", "joules", "dynamic_joules", "seconds", "watts", "p_idle"]].round(1).to_string())

    tabla, dev = riesgos()
    seccion("2. r̂ en nats por token")
    print(tabla.sort_values("val").round(4).to_string(index=False))

    E = energias()
    seccion("3. Energía por token (sesión, J/token)")
    cols = ["sesion", "modelo", "cuant", "atencion", "regimen", "j_tok", "cv", "din_tok", "cv_din", "watts",
            "s_tok", "gflop_tok", "p_idle"]
    print(E[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    for ses, es in E.groupby("sesion"):
        piv = es[es["atencion"] == "sdpa"].pivot_table(index=["modelo", "cuant"], columns="regimen", values="j_tok")
        piv["decod1/prefill"] = piv["decod1"] / piv["prefill"]
        piv["decod1/decod16"] = piv["decod1"] / piv["decod16"]
        print(f"\n{ses}: razones por token (sdpa)\n{piv.round(4).to_string()}")
        ea = es[es["cuant"] == "bf16"].pivot_table(index=["modelo", "regimen"], columns="atencion", values="j_tok")
        ea["eager/sdpa"] = ea["eager"] / ea["sdpa"]
        print(f"\n{ses}: eager contra sdpa (bf16)\n{ea.round(4).to_string()}")

    C = candidatos(tabla, E, A, args.regimen)
    por_nombre = {c.name: c for c in C}
    seccion(f"4. JIC, e_inf por token generado en {args.regimen}")
    for n in (0, 1e4, 1e5, 1e6, 1e7, 1e8):
        hull = lower_convex_hull([c.at(n) for c in C])
        print(f"N_inf = {n:>8.0e} tokens: envolvente " + ", ".join(f"{h.name} ({h.cost_joules:.3g} J)" for h in hull))
    B = args.presupuesto or float(np.median([c.e_train for c in C if c.e_train > 0]) * 10)
    print(f"\nRuta con B = {B:.4g} J:")
    for s in budget_route(C, B):
        print(f"  {s.n_low:10.3g} < N_inf ≤ {s.n_high:10.3g}: {s.candidate.name} (r̂ {s.candidate.risk:.4f})")
    for n in args.n_mu:
        try:
            sp = shadow_price([c.at(n) for c in C], B)
        except ValueError:
            continue
        mezcla = ", ".join(f"{nm} {w:.2f}" for nm, w in zip(sp.names, sp.weights) if w > 1e-6)
        print(f"  N_inf {n:.0e}: μ = {sp.mu:.3g} nats/token/J, único {sp.best_single.name}, mezcla [{mezcla}], "
              f"brecha {sp.duality_gap:.4f}")
        ties = jic_ties(dev[list(sp.names)].to_numpy(), [c.cost_joules for c in [c.at(n) for c in C]], sp.mu,
                        list(sp.names))
        emp = [t for t in ties if t.tied]
        regla = cheapest_tied(ties)
        print(f"    empatan con el ganador de JIC ({ties[0].name}): " + ", ".join(t.name for t in emp)
              + f"; regla de un EE → {regla.name}")
        prueba = tabla.set_index("candidato")
        for nm in {ties[0].name, regla.name, sp.best_single.name}:
            print(f"    {nm:20} r̂ val {prueba.loc[nm, 'val']:.4f}  prueba {prueba.loc[nm, 'test']:.4f}")

    seccion("4b. Con μ = 0 (solo riesgo): empates")
    ties = jic_ties(dev.to_numpy(), [por_nombre[c].e_train for c in dev.columns], 0.0, list(dev.columns))
    for t in ties[:8]:
        print(f"  {t.name:20} r̂ {t.risk:.4f}  Δ {t.delta:.4f} ± {t.se:.4f}  {'empata' if t.tied else ''}")

    seccion("5. Modelo físico de I2 fuera de muestra (bf16, energía dinámica por llamada)")
    import i2_resumen as i2

    filas = i2.datos_modelo(i2.energia_bert())
    cols = ["f16", "f32", "dram", "ops"]
    coef, _ = i2.ajuste(filas, cols, "din")
    print("coeficientes I2: " + ", ".join(f"{c} {v:.3g}" for c, v in zip(cols, coef)))
    ses = E["sesion"].max()
    b = E[(E["sesion"] == ses) & (E["cuant"] == "bf16") & E["bytes"].notna()].copy()
    b["pred"] = coef[0] * b["flops"] + coef[2] * b["bytes"] + coef[3] * b["ops"]
    b["pred_fic"] = i2.ajuste(filas, ["f16", "f32"], "din")[0][0] * b["flops"]
    b["error"] = b["pred"] / b["din"] - 1
    b["error_fic"] = b["pred_fic"] / b["din"] - 1
    print(b[["modelo", "atencion", "regimen", "din", "pred", "error", "pred_fic", "error_fic", "ops"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"MAPE: modelo completo {b['error'].abs().mean():.1%}, solo FLOPs {b['error_fic'].abs().mean():.1%}")


if __name__ == "__main__":
    main()
