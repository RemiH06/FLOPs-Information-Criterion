"""Datos sintéticos y gráficas de concept.ipynb y tutorial.ipynb. Los notebooks solo llaman a estas funciones."""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from jic import (
    Candidate,
    LifecycleCandidate,
    budget_route,
    hypervolume,
    mu_ranges,
    pareto_frontier,
    shadow_price,
)

# GitHub no ejecuta el JavaScript de Plotly: la salida lleva también un PNG.
pio.renderers.default = "plotly_mimetype+png"

GRIS, ACENTO, SEGUNDO, TINTA = "#b8b8b8", "#2f6f8f", "#c8553d", "#333333"
pio.templates["jic"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Arial, sans-serif", size=13, color=TINTA),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(gridcolor="#eeeeee", zeroline=False, linecolor="#999999"),
        yaxis=dict(gridcolor="#eeeeee", zeroline=False, linecolor="#999999"),
        width=760,
        height=460,
        margin=dict(l=70, r=30, t=60, b=60),
    )
)
pio.templates.default = "simple_white+jic"


def fic(m2ll: float, flops: float, k: float, alpha=5.0, beta=0.5, lam=0.3, s=1e6) -> float:
    """El FIC original, solo para mostrar su problema de unidades."""
    return m2ll + alpha * (lam * math.log(flops) + (1 - lam) * flops / s) + beta * k


def candidatos_sinteticos(n: int = 40, semilla: int = 0) -> list[LifecycleCandidate]:
    """
    Una búsqueda de hiperparámetros inventada con la forma de las de EO: el riesgo baja
    con rendimientos decrecientes en la energía de entrenamiento, con ruido. La energía
    por predicción crece poco con la de entrenamiento y varía mucho entre modelos: hay
    modelos caros de entrenar y baratos de usar, como la logística polinomial de EO.
    """
    rng = np.random.default_rng(semilla)
    e_train = np.exp(rng.uniform(math.log(2), math.log(400), n))
    riesgo = 0.45 + 0.9 / np.sqrt(e_train) + rng.gamma(2.0, 0.02, n)
    e_inf = 2e-6 * (e_train / 20) ** 0.3 * np.exp(rng.normal(0, 1.0, n))
    return [
        LifecycleCandidate(f"m{i:02d}", float(r), float(e), float(ei))
        for i, (r, e, ei) in enumerate(zip(riesgo, e_train, e_inf))
    ]


def fig_envolvente(cands: list[Candidate], presupuesto: float | None = None) -> go.Figure:
    """Candidatos, frontera de Pareto, envolvente convexa y rango de μ de cada vértice."""
    pareto = {c.name for c in pareto_frontier(cands)}
    rangos = mu_ranges(cands)
    fig = go.Figure()
    for nombre, grupo, color in (
        ("dominados", [c for c in cands if c.name not in pareto], GRIS),
        ("Pareto", [c for c in cands if c.name in pareto], SEGUNDO),
    ):
        fig.add_scatter(
            x=[c.cost_joules for c in grupo], y=[c.risk for c in grupo], mode="markers",
            name=nombre, marker=dict(color=color, size=7), text=[c.name for c in grupo],
            hovertemplate="%{text}<br>C = %{x:.3g} J<br>r̂ = %{y:.4f}<extra></extra>",
        )
    fig.add_scatter(
        x=[r.candidate.cost_joules for r in rangos], y=[r.candidate.risk for r in rangos],
        mode="lines+markers", name="envolvente convexa",
        line=dict(color=ACENTO, width=2), marker=dict(color=ACENTO, size=10),
        text=[f"{r.candidate.name}: μ de {r.mu_low:.2g} a {r.mu_high:.2g}" for r in rangos],
        hovertemplate="%{text}<extra></extra>",
    )
    if presupuesto is not None:
        riesgos = [c.risk for c in cands]
        fig.add_scatter(x=[presupuesto] * 2, y=[min(riesgos), max(riesgos)], mode="lines",
                        name=f"B = {presupuesto:g} J", line=dict(color=TINTA, dash="dot", width=1.5))
    fig.update_layout(title="Candidatos en (costo, riesgo)", legend=dict(x=0.62, y=0.98))
    fig.update_xaxes(type="log", title="C: energía (J, escala log)")
    fig.update_yaxes(title="r̂: riesgo (nats por ejemplo)")
    return fig


def fig_ruta(life: list[LifecycleCandidate], presupuesto: float) -> go.Figure:
    """Qué modelo cabe y gana en cada tramo de N_inf con presupuesto de vida fijo."""
    ruta = budget_route(life, presupuesto)
    fig = go.Figure()
    for seg in ruta:
        bajo = max(seg.n_low, 1e3)
        alto = seg.n_high if math.isfinite(seg.n_high) else bajo * 100
        fig.add_scatter(
            x=[bajo, alto], y=[seg.candidate.risk] * 2, mode="lines",
            line=dict(color=ACENTO, width=4), showlegend=False,
            hovertemplate=f"{seg.candidate.name}<br>N_inf hasta {seg.n_high:.3g}<extra></extra>",
        )
        fig.add_annotation(x=math.log10(math.sqrt(bajo * alto)), y=seg.candidate.risk,
                           text=seg.candidate.name, showarrow=False, yshift=12)
    fig.update_layout(title=f"Ruta de N_inf con presupuesto de vida B = {presupuesto:g} J")
    fig.update_xaxes(type="log", title="N_inf: predicciones esperadas (escala log)")
    fig.update_yaxes(title="r̂ del modelo elegido (nats por ejemplo)")
    return fig


def fig_presupuesto(cands: list[Candidate], puntos: int = 200) -> go.Figure:
    """
    μ del LP y brecha de dualidad del mejor modelo único al barrer B entre el más barato y
    el más caro. En escala log, el tramo con μ = 0 queda fuera de la gráfica.
    """
    costos = [c.cost_joules for c in cands]
    bs = np.geomspace(min(costos), max(costos), puntos)
    sps = [shadow_price(cands, float(b)) for b in bs]
    fig = go.Figure()
    fig.add_scatter(x=bs, y=[sp.mu for sp in sps], mode="lines", name="μ", line=dict(color=ACENTO, shape="hv"))
    fig.add_scatter(x=bs, y=[sp.duality_gap for sp in sps], mode="lines", name="brecha (nats por ejemplo)",
                    line=dict(color=SEGUNDO), yaxis="y2")
    fig.update_layout(
        title="Precio sombra y brecha según el presupuesto",
        # exponentformat: sin él, Plotly escribe 1e-4 como "100μ" y se confunde con el precio sombra.
        yaxis=dict(title="μ (nats por ejemplo por J, escala log)", type="log", exponentformat="power"),
        yaxis2=dict(title="brecha (nats por ejemplo)", overlaying="y", side="right", showgrid=False,
                    tickmode="auto", rangemode="tozero"),
        legend=dict(x=0.6, y=0.98),
    )
    fig.update_xaxes(type="log", title="B: presupuesto (J, escala log)")
    return fig


def fig_hipervolumen(trials: dict[str, list[Candidate]], referencia: tuple[float, float]) -> go.Figure:
    """Hipervolumen en (log10 C, r̂) acumulado trial a trial, una curva por búsqueda."""
    fig = go.Figure()
    for (nombre, cands), color in zip(trials.items(), (ACENTO, SEGUNDO, GRIS)):
        hv = [hypervolume(cands[: k + 1], referencia) for k in range(len(cands))]
        fig.add_scatter(x=list(range(1, len(hv) + 1)), y=hv, mode="lines", name=nombre,
                        line=dict(color=color, shape="hv"))
    fig.update_layout(title="Hipervolumen acumulado por trial", legend=dict(x=0.75, y=0.1))
    fig.update_xaxes(title="trial")
    fig.update_yaxes(title="hipervolumen en (log10 J, nats por ejemplo)")
    return fig
