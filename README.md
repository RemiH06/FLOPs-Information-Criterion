![Build with Love](http://ForTheBadge.com/images/badges/built-with-love.svg)

```ascii
     ██╗██╗ ██████╗
     ██║██║██╔════╝
     ██║██║██║
     ██║██║██║
     ██║██║╚██████╗
     ╚═╝╚═╝ ╚═════╝
   by RemLam (@RemiH06)
```

![Maintained](https://img.shields.io/badge/Maintained%3F-yes-green.svg?style=for-the-badge)
![License](https://img.shields.io/badge/License-AGPL%20v3-blue.svg?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge)

---

## Qué es JIC

**JIC (Joule Information Criterion)** es un criterio de selección de modelos, en la
tradición de AIC y BIC, que pondera el riesgo predictivo de un modelo contra la
energía real (en Joules) que cuesta entrenarlo y usarlo.

```
JIC(m) = r̂(m) + μ·C(m)
C(m)   = E_train + N_inf·e_inf
μ      = dual de  min Σ wᵢ r̂ᵢ  s.a.  Σ wᵢ Cᵢ ≤ B, Σ wᵢ = 1, w ≥ 0
```

- `r̂`: riesgo por ejemplo fuera de muestra (deviance media, en nats por ejemplo).
  Por ejemplo, no total, para que μ no dependa del tamaño de validación.
- `JIC` está en las mismas unidades que `r̂`: nats por ejemplo.
- `C`: costo energético del ciclo de vida, en Joules. `N_inf` son las predicciones esperadas:
  con `N_inf = 0` el análisis es solo de entrenamiento.
- `μ` (nats por ejemplo por Joule): el precio sombra de un presupuesto de energía `B`. No se elige a
  mano: es la variable dual de la restricción de presupuesto de un LP sobre los
  modelos ya medidos. Si el presupuesto no se agota, μ = 0 (holgura complementaria).

Consecuencias útiles: solo los modelos de la envolvente convexa inferior de
(costo, riesgo) pueden ganar para algún μ, y elegir un solo modelo en vez de la mezcla
óptima del LP abre una brecha de dualidad que la librería reporta.

La energía se mide, no se supone: dos modelos pueden tener los mismos FLOPs y gastar
distinta energía (el caso de FlashAttention, que reduce el tráfico a memoria). Un
criterio basado solo en FLOPs no lo distingue; JIC sí.

Es un trabajo de tesis en curso. El marco (historia de FIC a JIC, derivación desde MDL
con recursos y resultados sobre la envolvente) está en [docs/i3_marco.md](docs/i3_marco.md),
y una versión recorrible con gráficas en [concept.ipynb](concept.ipynb).

### De FIC a JIC

El proyecto arrancó como FIC (FLOPs Information Criterion), que penalizaba FLOPs con
una constante de normalización elegida a mano. Una auditoría encontró que el nombre
choca con el Focused Information Criterion, que esa constante rompía el ranking al
cambiar de unidades y que el término de parámetros dominaba la fórmula. Una primera
versión de JIC (`D + log(FLOPs) + μ·E + 2k`) arregló las unidades, pero `2k` contaba
doble con deviance de validación, `log(FLOPs)` no pesaba y μ dependía de `n`; la v2
de arriba quita ambos términos y saca μ de un LP. FIC sigue disponible como caso
límite (`fic_as_special_case`: energía proporcional a FLOPs).

---

## Instalación

```bash
git clone https://github.com/RemiH06/FLOPs-Information-Criterion.git
cd FLOPs-Information-Criterion
pip install -e .               # numpy y scipy
pip install -e ".[energy]"     # psutil y nvidia-ml-py: medir energía en GPU NVIDIA
pip install -e ".[torch]"      # torch: contar FLOPs
pip install -e ".[dev]"        # pytest
pip install -e ".[notebook]"   # plotly, kaleido, jupyter y pandas: los notebooks
```

---

## Uso

### Riesgo, costo y precio sombra

```python
from jic import Candidate, binary_risk, compare, lifecycle_cost, shadow_price

candidatos = [
    Candidate("logistica", risk=binary_risk(y_val, p_log), cost_joules=lifecycle_cost(40.0, 2e-6, n_inf=0)),
    Candidate("mlp",       risk=binary_risk(y_val, p_mlp), cost_joules=lifecycle_cost(300.0, 1e-5, n_inf=0)),
    # ...
]

sp = shadow_price(candidatos, budget_joules=2000)
sp.mu             # nats por ejemplo por Joule; 0 si el presupuesto sobra
sp.weights        # mezcla óptima del LP
sp.best_single    # mejor modelo único que cabe en el presupuesto
sp.duality_gap    # riesgo de best_single menos el valor del LP
sp.budget_active  # si la restricción se agota

ranking = compare(candidatos, sp.mu)
```

Si solo hay deviance de entrenamiento (p. ej. una logística con lasso),
`aic_risk(D_train, df, n) = (D_train + 2·df)/n` estima el riesgo fuera de muestra.

### Varios recursos, un precio sombra por cada uno

```python
from jic import ResourceCandidate, compare_resources, shadow_prices

# costos: (J de entrenamiento, J de inferencia por millón de predicciones)
modelos = [
    ResourceCandidate("logistica", 0.62, (40.0, 2.0)),
    ResourceCandidate("mlp",       0.55, (300.0, 10.0)),
]
sp = shadow_prices(modelos, budgets=(200.0, 50.0))
sp.mu              # (nats/ejemplo por J de entrenamiento, por J de inferencia); 0 en el recurso que sobra
compare_resources(modelos, sp.mu)
```

`JIC = r̂ + Σ_k μ_k·C_k`. Cada recurso conserva sus unidades, así que no hace falta
convertir uno en otro. `shadow_price` es el caso de un solo recurso.

### Análisis sobre la envolvente

```python
from jic import LifecycleCandidate, budget_route, extremes, hypervolume, mu_ranges, n_inf_crossing

vida = [LifecycleCandidate("logistica", 0.62, e_train=60.0, e_inf=1e-7),
        LifecycleCandidate("mlp",       0.55, e_train=40.0, e_inf=2e-6)]

n_inf_crossing(*vida)              # N_inf en que sus costos empatan: ΔE_train / Δe_inf
n_inf_crossing(*vida, mu=0.002)    # N_inf en que empata su JIC
for tramo in budget_route(vida, budget_joules=150):
    tramo.n_low, tramo.n_high, tramo.candidate.name   # qué modelo cabe y gana en cada tramo de N_inf

candidatos = [c.at(n_inf=1e8) for c in vida]          # Candidate con C = E_train + N_inf·e_inf
mu_ranges(candidatos)              # por vértice de la envolvente: μ en que JIC lo elige
hypervolume(candidatos, reference=(1e3, 1.0))         # área dominada en (log10 C, r̂)
extremes(candidatos, mu=0.002)     # menor riesgo, JIC, más barato de la frontera, peor riesgo
```

`budget_route` es exacta: un modelo cabe mientras `N_inf ≤ (B − E_train) / e_inf`, así
que la elección solo cambia en esos umbrales. El rango de μ de un vértice dice cuánto
puede moverse el presupuesto antes de que cambie la elección: con `B` entre dos vértices
vecinos, el μ del LP es la frontera común de sus intervalos.

### Incertidumbre

r̂ es una media de deviances por ejemplo, así que su error sale de esas deviances. Dos
modelos evaluados en los mismos ejemplos se comparan con la diferencia pareada, que tiene
mucho menos error que cada r̂ por separado.

```python
from jic import bootstrap_selection, cheapest_tied, jic_ties, n_inf_decisions, perfect_information

# dev: (ejemplos de validación, modelos), deviance de cada ejemplo; costos en J
empates = jic_ties(dev, costos, mu=0.0012, names=nombres, cost_se=ee_costos)  # z = 1 por defecto
cheapest_tied(empates)             # regla de un error estándar: el más barato de los que empatan
boot = bootstrap_selection(dev, costos, budget_joules=20, names=nombres, cost_cv=0.06)
boot.p_best, boot.p_hull, boot.mu_interval(0.9)   # qué tan seguido gana cada uno; μ con intervalo

for regla in n_inf_decisions(vida, budget_joules=300, n_inf_samples=muestras_de_n, alpha=0.05):
    regla.rule, regla.n_inf, regla.choice, regla.violation   # esperado, probabilístico, robusto
perfect_information(vida, 300, muestras_de_n).risk         # r̂ si se conociera N_inf
```

C es lineal y creciente en N_inf, así que cada regla se reduce a evaluar en un N
efectivo: la media, el cuantil 1 − α o el máximo. Con N_inf determinista coinciden.

### Medir energía en la GPU

```python
from jic import idle_power, measure_gpu_energy, dynamic_joules

reposo = idle_power(30)                 # P_idle = reposo.mean_watts
with measure_gpu_energy() as m:
    entrenar(modelo)
m.result.joules, m.result.seconds, m.result.method
dynamic_joules(m.result, reposo.mean_watts)   # energía por encima del reposo
```

Usa el contador acumulado de NVML (`nvmlDeviceGetTotalEnergyConsumption`). Si el
driver no lo soporta, integra la potencia muestreada a 10 Hz; `method` dice cuál se
usó. Solo mide la GPU: en Windows no hay RAPL para CPU y memoria.

Para tareas cortas, `measure_repeated` repite la tarea dentro de una ventana de al
menos 2 s y divide entre las repeticiones. El contador se actualiza cada ~100 ms, así
que medir una sola ejecución corta da casi puro ruido:

```python
from jic import measure_repeated, torch_gpu_warmup

m, salida = measure_repeated(lambda: entrenar(modelo), min_seconds=2.0, warmup=torch_gpu_warmup)
m.joules, m.seconds, m.runs   # por ejecución
```

### Contar FLOPs

```python
from jic import count_torch_bytes, count_torch_flops, sparse_linear_flops

count_torch_flops(modelo, x).total        # torch.utils.flop_counter.FlopCounterMode
sparse_linear_flops(X_csr.nnz)            # 2·nnz: lineal sobre entradas dispersas (TF-IDF)
b = count_torch_bytes(modelo, x)          # tráfico sin fusionar: cada operación lee entradas y escribe salida
b.total, b.operations                     # bytes y operaciones (≈ lanzamientos de kernel) para el modelo físico
```

### Proponer un presupuesto desde el hardware

```python
from jic import detect_hardware, estimate_energy_budget

B = estimate_energy_budget(detect_hardware(), duration_seconds=600)  # límite de potencia de la GPU × tiempo
```

Ejemplo completo sin GPU: `python jic/examples/basic_usage.py`. Recorrido con datos medidos
(precio sombra, rangos de μ, ruta de N_inf, dos presupuestos, TPE contra NSGA-II y la
ejecución como candidato): [tutorial.ipynb](tutorial.ipynb).

---

## Estructura del proyecto

```
jic/
  joule_information_criterion.py  # la fórmula, la geometría y el dual (única fuente de verdad)
  analysis.py                     # ruta de N_inf, rangos de μ, hipervolumen y extremos
  uncertainty.py                  # empates con error estándar, bootstrap de la decisión, N_inf incierto
  risk.py                         # riesgo por ejemplo y AIC/n
  energy.py                       # medición de energía por NVML
  flops.py                        # FLOPs nativos de PyTorch y bytes sin fusionar
  hardware.py                     # detección de hardware y presupuesto
  examples/
  tests/
concept.ipynb                     # marco conceptual con datos sintéticos (sin GPU)
tutorial.ipynb                    # la librería sobre energía medida (EO e I2), sin GPU
concepto.py                       # datos sintéticos y gráficas de los dos notebooks
tutorial/                         # resultados medidos de EO y su carga
docs/                             # un texto por iteración: i1_e3, i2_ejecucion, i3_marco, i4_incertidumbre
```

```bash
pytest jic/tests
```

---

## Estado y siguientes pasos

Primer uso real (terminado): un proyecto de Estimación Óptima que eligió
hiperparámetros de logística, MLP y transformers con energía medida en una RTX 3060.
JIC cedió de 0.8 a 2.7 puntos de accuracy en prueba a cambio de 9 a ~2,900 veces menos
energía, y ningún transformer entró a la envolvente convexa.

Medido después en la misma GPU: FlashAttention gasta de 66 a 82 % menos energía que la
atención sin fusionar con los mismos FLOPs ([docs/i1_e3.md](docs/i1_e3.md)), y un tope
de potencia baja 28 a 31 % la energía de inferencia de bert-mini sin cambiar FLOPs ni
salida ([docs/i2_ejecucion.md](docs/i2_ejecucion.md)). Un modelo físico con FLOPs,
bytes y operaciones predice la energía con 17 % de error, contra 49 % con FLOPs solos.
Con barras de error ([docs/i4_incertidumbre.md](docs/i4_incertidumbre.md)): tres
distilbert empatan en riesgo con el mejor MLP dentro del error estándar, y la regla de un
error estándar elige el MLP, 130 veces más barato; con N_inf incierto, presupuestar con
su media se pasa del presupuesto 7 a 23 % de las veces. Siguiente: un LLM chico.

---

## Licencia

GNU Affero GPL v3.0, ver [LICENSE](LICENSE).
