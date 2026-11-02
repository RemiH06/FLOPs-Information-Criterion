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
tradición de AIC y BIC, que penaliza no solo el desajuste estadístico sino el costo
energético real (en Joules) de entrenar/ejecutar el modelo.

```
JIC = deviance + log(FLOPs) + mu * Energia_Joules + params_penalty(k)
```

- `deviance` (-2·log L): ajuste estadístico, en nats.
- `log(FLOPs)`: complejidad computacional en el sentido de la complejidad Kt de
  Levin y el speed prior de Schmidhuber. Sin coeficiente libre.
- `mu * Energia_Joules`: precio sombra de un presupuesto energético, derivado vía
  dualidad Lagrangiana (`estimate_shadow_price`) a partir de modelos ya evaluados,
  no elegido a mano.
- `params_penalty(k)`: AIC-style (`2k`) o BIC-style (`log(n)·k`).

FLOPs y energía son entradas separadas a propósito: dos modelos pueden tener el mismo
conteo de FLOPs y distinta energía real (el caso de FlashAttention, motivación
empírica central de este proyecto). Un criterio basado solo en FLOPs no puede
capturar esa distinción; JIC sí, porque el término de energía es independiente del
de complejidad.

Este proyecto es un trabajo de tesis en curso. El detalle teórico completo (historia,
auditoría, anclas, siguientes pasos) vive en [CLAUDE.md](CLAUDE.md).

### JIC no es FIC con otro nombre

El proyecto arrancó como FIC (FLOPs Information Criterion), penalizando solo FLOPs
con una constante de normalización elegida a mano. Una auditoría teórica encontró
tres problemas: colisión de nombre con el Focused Information Criterion ya existente
en la literatura, falta de invariancia de escala (esa constante rompía el ranking
entre modelos al cambiar de unidad), y el penalty de parámetros dominando la fórmula.
FIC se recupera como caso límite de JIC (`fic_as_special_case`): asumir energía
proporcional a FLOPs con una tasa fija arbitraria. Ver CLAUDE.md sección 1 para el
detalle completo, incluyendo por qué también se descartaron los nombres RIC y EIC.

---

## Instalación

```bash
git clone https://github.com/RemiH06/FLOPs-Information-Criterion.git
cd FLOPs-Information-Criterion
pip install -e .
```

No hace falta publicar a PyPI para esto, la instalación editable ya da import limpio
(`import jic`) sin hacks de `sys.path`. Extras opcionales:

```bash
pip install -e ".[optimizer]"  # torch, para jic.optimizer (NAS)
pip install -e ".[energy]"     # psutil + pynvml, para jic.hardware
pip install -e ".[dev]"        # pytest
```

---

## Uso básico

```python
from jic import ModelObservation, estimate_shadow_price, evaluate, compare

observaciones = [
    ModelObservation(name="chico",   deviance=120.0, flops=1e5, energy_joules=0.8, n_params=500,  n_samples=1000),
    ModelObservation(name="mediano", deviance=95.0,  flops=3e5, energy_joules=2.1, n_params=1200, n_samples=1000),
    ModelObservation(name="grande",  deviance=80.0,  flops=9e5, energy_joules=6.5, n_params=3000, n_samples=1000),
]

# mu (precio sombra, nats/Joule) se deriva de los datos, no se adivina
estimado = estimate_shadow_price(observaciones, budget_joules=3.0)
print(f"mu = {estimado.mu:.3f} (bootstrap={estimado.is_bootstrap})")

resultados = compare(observaciones, mu=estimado.mu)
for r in resultados:
    print(f"{r.name}: JIC={r.jic:.2f}")
```

### Presupuesto de energía a partir del hardware real

```python
from jic import detect_hardware, estimate_energy_budget

hw = detect_hardware(cpu_tdp_watts=15.0)  # TDP de la hoja de datos del chip, no se adivina
presupuesto = estimate_energy_budget(hw, duration_seconds=60.0)
```

`cpu_tdp_watts` no se detecta automáticamente: no existe una API estándar
multiplataforma para leerlo (Windows no tiene RAPL nativo). El GPU sí se detecta
real vía NVML (`pynvml`) cuando hay una GPU NVIDIA disponible.

### Contador de FLOPs

```python
from jic import count_flops, count_model_flops

with count_flops() as counter:
    resultado = modelo(datos)
print(counter.get_total_flops())
```

Soporta NumPy, PyTorch y TensorFlow vía intercepción de funciones. Limitación
conocida: no intercepta ufuncs de NumPy (`np.add`, `np.multiply`, etc, ver
`jic/flop_counter.py`) ni estimadores de scikit-learn (no son operaciones
tensoriales, necesitan fórmulas propias por tipo de estimador). Este backend es
interino: el plan es migrar a perfiladores nativos por framework (`torch.utils.
flop_counter`, `fvcore`/`calflops`, `jax` cost_analysis) en vez de mantener el
interceptor manual — ver CLAUDE.md sección 6.

### Búsqueda de arquitectura (NAS)

```python
from jic.optimizer import Architecture, JICObjective

arch = Architecture({"num_layers": 2, "neurons": [64, 32], "activation": "relu", "dropout": 0.1, "batch_norm": False})
# ... entrenar, medir flops, params, log_likelihood, energy_joules ...
jic_obj = JICObjective(mu=1.5)  # mu obligatorio, sin default
valor = jic_obj.evaluate(arch)
```

`JICObjective` requiere `architecture.energy_joules` ya medido: no lo adivina. La
medición automática de energía todavía no está integrada aquí (ver CLAUDE.md
sección 6).

---

## Estructura del proyecto

```
jic/
  joule_information_criterion.py  # la formula (unica fuente de verdad)
  hardware.py                     # deteccion de hardware y presupuesto de energia
  flop_counter.py                 # contador de FLOPs (backend interino)
  model_profiler.py               # perfilado de modelos completos
  optimizer/                      # busqueda de arquitectura (NAS), requiere torch
  examples/
  tests/
```

---

## Estado y siguientes pasos

Ver [CLAUDE.md](CLAUDE.md) para el detalle completo: historia del pivote FIC→JIC,
anclas teóricas, principios de diseño, y los siguientes pasos priorizados
(experimento E3 de FlashAttention, soporte multi-librería, etc).

---

## Licencia

GNU Affero GPL v3.0, ver [LICENSE](LICENSE).
