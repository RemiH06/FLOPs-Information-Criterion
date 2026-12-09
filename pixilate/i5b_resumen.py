"""
Resumen de I5b en Aerilate, con lo que `i5b_llm.py` dejó en `resultados/i5b/`
(y lo de I5 en `resultados/i5/`: r̂ de bf16, int8 y nf4, E_train de los LoRA):

    python pixilate/i5b_resumen.py [--presupuesto 2e5] [--dinamica] [--i5b DIR]

1. Condiciones de la sesión: P_idle de GPU y del paquete del CPU, edad de las muestras.
2. r̂ en nats por token, con los candidatos fp32 (los que corren en CPU).
3. e_inf por token con GPU + CPU, total y dinámica, con su CV, y cuánto subestimaba I5
   (solo GPU) la energía de los candidatos en GPU.
4. La envolvente de I5 rehecha: solo GPU como en I5 contra GPU + CPU, por régimen.
5. CPU contra GPU: mismos pesos en los dos dispositivos, quién entra a la envolvente,
   cruces de N_inf y la ruta con presupuesto fijo.

Supuestos: E_train es el de I5 (energía de GPU del LoRA; el CPU no se midió al ajustar).
El r̂ de los candidatos bf16 en CPU es el de bf16 en GPU (el riesgo en fp32 se verificó
igual en los dos dispositivos; en bf16 el orden de suma cambia, se declara).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import i5_resumen as i5r  # agrega RAIZ al path y da ajustes() y energias() de I5
from jic import LifecycleCandidate, budget_route, lower_convex_hull, n_inf_crossing, shadow_price

I5B = i5r.RAIZ / "pixilate" / "resultados" / "i5b"
N_GRID = (0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)


def seccion(t: str) -> None:
    print(f"\n== {t} ==")


def riesgos(carpeta: Path) -> pd.DataFrame:
    """r̂ por candidato y corte: I5 (bf16, int8, nf4) más fp32 de I5b."""
    r = pd.concat([pd.read_csv(i5r.I5 / "riesgo.csv"), pd.read_csv(carpeta / "riesgo_fp32.csv")])
    t = r.groupby(["candidato", "modelo", "adaptacion", "cuant", "corte"])[["nll", "tokens"]].sum()
    t["r"] = t["nll"] / t["tokens"]
    return t["r"].unstack("corte").reset_index()


def leer_energia(carpeta: Path) -> pd.DataFrame:
    filas = []
    for ruta in sorted(glob.glob(str(carpeta / "energia_*.csv"))):
        e = pd.read_csv(ruta)
        e["sesion"] = Path(ruta).stem
        filas.append(e)
    if not filas:
        raise SystemExit(f"No hay energia_*.csv en {carpeta}")
    return pd.concat(filas)


def energias(e: pd.DataFrame) -> pd.DataFrame:
    """J por token: GPU, CPU, total y dinámica, con CV entre repeticiones."""
    e = e.copy()
    e["gpu_tok"] = e["joules_gpu"] / e["tokens"]
    e["cpu_tok"] = e["joules_cpu"] / e["tokens"]
    e["j_tok"] = e["gpu_tok"] + e["cpu_tok"]
    e["din_tok"] = (e["dynamic_gpu"] + e["dynamic_cpu"]) / e["tokens"]
    e["din_cpu_tok"] = e["dynamic_cpu"] / e["tokens"]
    e["din_gpu_tok"] = e["dynamic_gpu"] / e["tokens"]
    g = e.groupby(["sesion", "dispositivo", "modelo", "cuant", "regimen"])
    out = g.agg(j_tok=("j_tok", "mean"), gpu_tok=("gpu_tok", "mean"), cpu_tok=("cpu_tok", "mean"),
                din_tok=("din_tok", "mean"), din_cpu_tok=("din_cpu_tok", "mean"), din_gpu_tok=("din_gpu_tok", "mean"),
                w_gpu=("watts_gpu", "mean"), w_cpu=("watts_cpu", "mean"), s_tok=("seconds", "mean"),
                tokens=("tokens", "first"), reps=("rep", "nunique"), edad_ms=("edad_ms", "max"))
    out["cv"] = g["j_tok"].std() / out["j_tok"]
    out["cv_din"] = g["din_tok"].std() / out["din_tok"]
    out["cv_cpu"] = g["cpu_tok"].std() / out["cpu_tok"]
    out["frac_cpu"] = out["cpu_tok"] / out["j_tok"]
    out["s_tok"] /= out["tokens"]
    return out.reset_index()


def candidatos(tabla: pd.DataFrame, E: pd.DataFrame, A: pd.DataFrame, regimen: str, dinamica: bool,
               columna: str | None = None) -> list[LifecycleCandidate]:
    """Un candidato por (pesos, cuantización, dispositivo) medido en el régimen dado."""
    col = columna or ("din_tok" if dinamica else "j_tok")
    e = E[E["regimen"] == regimen].set_index(["dispositivo", "modelo", "cuant"])[col]
    r = tabla.set_index(["modelo", "adaptacion", "cuant"])["val"]
    out = []
    for (disp, modelo, cuant), e_inf in e.items():
        for (m, adapt, c), riesgo in r.items():
            if m != modelo or c != cuant:
                continue
            e_tr = 0.0 if adapt == "base" else float(
                A.loc[(modelo, adapt), "dynamic_joules" if dinamica else "joules"])
            out.append(LifecycleCandidate(f"{modelo}-{adapt}-{cuant}@{disp}", float(riesgo), e_tr, float(e_inf)))
    return out


def envolvente(C: list[LifecycleCandidate], n: float) -> str:
    return ", ".join(f"{h.name} ({h.cost_joules:.3g} J)" for h in lower_convex_hull([c.at(n) for c in C]))


def cpu_contra_gpu(C: list[LifecycleCandidate], B: float, n_mu: list[float]) -> None:
    cpu = [c for c in C if c.name.endswith("@cpu")]
    gpu = [c for c in C if c.name.endswith("@gpu")]
    if not cpu or not gpu:
        print("  faltan candidatos de uno de los dos dispositivos")
        return

    # a) Mismos pesos: el CPU solo puede ganar si su e_inf es menor (mismo E_train, r̂ casi igual).
    print("  a) mismos pesos, el candidato más barato de cada dispositivo:")
    pesos = {c.name.split("-")[0] + "-" + c.name.split("-")[1] for c in cpu}
    for p in sorted(pesos):
        bc = min((c for c in cpu if c.name.startswith(p + "-")), key=lambda c: c.e_inf)
        bg = min((c for c in gpu if c.name.startswith(p + "-")), key=lambda c: c.e_inf)
        print(f"     {p:15} CPU {bc.name:24} {bc.e_inf:.4g} J/token r̂ {bc.risk:.4f} | "
              f"GPU {bg.name:24} {bg.e_inf:.4g} J/token r̂ {bg.risk:.4f} | CPU/GPU {bc.e_inf / bg.e_inf:.3g}")

    # b) ¿Entra algún candidato de CPU a la envolvente conjunta?
    en_env = {n: {h.name for h in lower_convex_hull([c.at(n) for c in C])} for n in N_GRID}
    cpu_dentro = {n: sorted(s for s in nombres if s.endswith("@cpu")) for n, nombres in en_env.items()}
    print("  b) candidatos de CPU en la envolvente conjunta:")
    por_nombre = {c.name: c for c in C}
    for n, s in cpu_dentro.items():
        # Δr̂ contra el mejor de GPU: si es del orden de 1e-4, entra por redondeo (fp32 contra bf16), no por el CPU.
        det = [f"{x} (Δr̂ {por_nombre[x].risk - min(g.risk for g in gpu):+.1e} contra el mejor de GPU)" for x in s]
        print(f"     N_inf {n:8.0e}: {', '.join(det) if det else 'ninguno'}")

    # c) Cruces de N_inf entre los de CPU y los de GPU que alguna vez están en la envolvente.
    #    Sin μ: empate de costo; con μ (del LP en n_mu): empate de JIC.
    vistos = set().union(*en_env.values())
    pc = [c for c in cpu if c.name in vistos] or [min(cpu, key=lambda c: c.e_inf)]
    pg = [c for c in gpu if c.name in vistos]
    mus = {}
    for n in n_mu:
        try:
            mus[n] = shadow_price([c.at(n) for c in C], B).mu
        except ValueError:
            pass
    print("  c) cruces (N_inf en que empatan; '—' si no hay N_inf > 0):")
    fmt = lambda x: "—" if x is None else f"{x:.3g}"  # noqa: E731
    hay = False
    for a in pc:
        for b in pg:
            costo = n_inf_crossing(a, b)
            con_mu = {n: n_inf_crossing(a, b, mu) for n, mu in mus.items() if mu > 0}
            hay |= costo is not None or any(v is not None for v in con_mu.values())
            print(f"     {a.name:24} vs {b.name:24} costo {fmt(costo):>8}  "
                  + "  ".join(f"JIC(μ de N={n:.0e}) {fmt(v)}" for n, v in con_mu.items()))
    if not hay:
        print("     ningún par cruza: la elección entre CPU y GPU no depende de N_inf")

    # d) Ruta con presupuesto fijo.
    print(f"  d) ruta con B = {B:.4g} J:")
    try:
        for s in budget_route(C, B):
            print(f"     {s.n_low:10.3g} < N_inf ≤ {s.n_high:10.3g}: {s.candidate.name} (r̂ {s.candidate.risk:.4f})")
    except ValueError as err:
        print(f"     {err}")
    for n, mu in mus.items():
        sp = shadow_price([c.at(n) for c in C], B)
        mezcla = ", ".join(f"{nm} {w:.2f}" for nm, w in zip(sp.names, sp.weights) if w > 1e-6)
        print(f"     N_inf {n:.0e}: μ = {mu:.3g}, único {sp.best_single.name}, mezcla [{mezcla}], "
              f"brecha {sp.duality_gap:.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--i5b", type=Path, default=I5B, help="carpeta con riesgo_fp32.csv y energia_*.csv")
    p.add_argument("--presupuesto", type=float, default=None, help="B de vida en J (default: mediana de E_train × 10)")
    p.add_argument("--n-mu", type=float, nargs="+", default=[1e5, 1e6], help="N_inf para μ y cruces de JIC")
    p.add_argument("--dinamica", action="store_true", help="envolventes y cruces con energía dinámica")
    args = p.parse_args()

    bruto = leer_energia(args.i5b)
    ses = bruto["sesion"].max()
    bruto = bruto[bruto["sesion"] == ses]
    # La repetición 0 de la primera variante de la sesión es arranque en frío (inicializar cuBLAS y
    # los kernels): en 2026-12-09 su prefill tardó 3.3 s contra 0.09 s de las demás. Se descarta.
    primera = tuple(bruto.iloc[0][["dispositivo", "modelo", "cuant"]])
    frio = (bruto[["dispositivo", "modelo", "cuant"]].apply(tuple, axis=1) == primera) & (bruto["rep"] == 0)
    bruto = bruto[~frio]
    seccion(f"1. Condiciones de la sesión {ses}")
    p0 = bruto.iloc[0]
    print(f"P_idle GPU {p0['p_idle_gpu_start']:.1f} → {p0['p_idle_gpu_end']:.1f} W; "
          f"paquete del CPU {p0['p_idle_cpu_start']:.1f} → {p0['p_idle_cpu_end']:.1f} W")
    print(f"edad máxima de la muestra del CPU: {bruto['edad_ms'].max():.0f} ms; "
          f"ventana CPU/GPU: {(bruto['seconds_cpu'] / bruto['seconds']).describe()[['min', 'max']].round(3).to_dict()}")
    if max(p0["p_idle_cpu_start"], p0["p_idle_cpu_end"]) > 40:
        print("AVISO: P_idle del paquete alto (> 40 W): ¿quedó una sesión de Windows abierta?")

    tabla = riesgos(args.i5b)
    seccion("2. r̂ en nats por token")
    print(tabla.sort_values("val").round(4).to_string(index=False))

    E = energias(bruto)
    seccion("3. Energía por token con GPU + CPU (J/token)")
    cols = ["dispositivo", "modelo", "cuant", "regimen", "j_tok", "cv", "gpu_tok", "cpu_tok", "cv_cpu", "frac_cpu",
            "din_tok", "cv_din", "din_cpu_tok", "w_gpu", "w_cpu", "s_tok", "reps"]
    print(E[cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    E5 = i5r.energias()
    E5 = E5[(E5["sesion"] == E5["sesion"].max()) & (E5["atencion"] == "sdpa")]
    comp = E[E["dispositivo"] == "gpu"].merge(E5[["modelo", "cuant", "regimen", "j_tok"]],
                                              on=["modelo", "cuant", "regimen"], suffixes=("", "_i5"))
    if len(comp):
        comp["gpu/i5"] = comp["gpu_tok"] / comp["j_tok_i5"]
        comp["total/i5"] = comp["j_tok"] / comp["j_tok_i5"]
        print("\nCandidatos en GPU: I5 (solo GPU, otra sesión) contra I5b")
        print(comp[["modelo", "cuant", "regimen", "j_tok_i5", "gpu_tok", "j_tok", "gpu/i5", "total/i5"]]
              .to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    A = i5r.ajustes()
    B = args.presupuesto or float(np.median(A["dynamic_joules" if args.dinamica else "joules"]) * 10)
    tipo = "dinámica" if args.dinamica else "total"
    for reg in sorted(E["regimen"].unique()):
        seccion(f"4. Envolvente en {reg} (energía {tipo})")
        solo_gpu = candidatos(tabla, E[E["dispositivo"] == "gpu"], A, reg, args.dinamica,
                              "din_gpu_tok" if args.dinamica else "gpu_tok")
        con_cpu = candidatos(tabla, E, A, reg, args.dinamica)
        for n in N_GRID:
            print(f"N_inf {n:8.0e}  solo GPU (como I5): {envolvente(solo_gpu, n)}")
            print(f"{'':14}  GPU + CPU:          {envolvente(con_cpu, n)}")
        seccion(f"5. CPU contra GPU en {reg} (energía {tipo})")
        cpu_contra_gpu(con_cpu, B, args.n_mu)


if __name__ == "__main__":
    main()
