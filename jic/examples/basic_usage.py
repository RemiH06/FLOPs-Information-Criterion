"""
Uso mínimo de JIC v2 con números inventados (no requiere GPU ni torch).

En un estudio real, `risk` sale de `binary_risk` sobre validación y los costos
de `measure_gpu_energy`:

    with measure_gpu_energy() as m:
        entrenar(modelo)
    e_train = m.result.joules
"""

from jic import Candidate, compare, lifecycle_cost, lower_convex_hull, shadow_price

# (riesgo por ejemplo en validación, E_train en J, e_inf en J por predicción)
MEDICIONES = {
    "logistica": (0.62, 40.0, 2e-6),
    "mlp_chico": (0.55, 300.0, 1e-5),
    "mlp_grande": (0.53, 1500.0, 4e-5),
    "transformer": (0.40, 9000.0, 5e-4),
}


def candidatos(n_inf: float) -> list[Candidate]:
    return [Candidate(name, r, lifecycle_cost(e_tr, e_inf, n_inf)) for name, (r, e_tr, e_inf) in MEDICIONES.items()]


if __name__ == "__main__":
    cands = candidatos(n_inf=0)  # análisis de entrenamiento
    print("Envolvente convexa:", [c.name for c in lower_convex_hull(cands)])

    print(f"\n{'B (J)':>8} {'μ (nats/ej/J)':>12} {'activa':>7} {'mejor único':>12} {'brecha':>8}")
    for budget in (50, 500, 2000, 10_000, 20_000):
        sp = shadow_price(cands, budget)
        print(f"{budget:>8} {sp.mu:>12.2e} {str(sp.budget_active):>7} {sp.best_single.name:>12} {sp.duality_gap:>8.4f}")

    sp = shadow_price(cands, budget_joules=2000)
    print(f"\nRanking JIC con μ = {sp.mu:.2e} (B = 2000 J):")
    for r in compare(cands, sp.mu):
        print(f"  {r.name:<12} JIC = {r.jic:.4f}  (r̂ = {r.risk:.2f}, μ·C = {r.energy_term:.4f})")

    print("\nModelo elegido según N_inf (B = mitad del costo del más caro):")
    for n_inf in (0, 1e6, 1e8, 1e10):
        cands = candidatos(n_inf)
        budget = max(c.cost_joules for c in cands) / 2
        sp = shadow_price(cands, budget)
        print(f"  N_inf = {n_inf:>8.0e}: {compare(cands, sp.mu)[0].name}")
