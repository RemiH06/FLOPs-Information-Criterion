# I5. JIC con LLMs: tamaño, ajuste fino y cuantización con N_inf en tokens

Iteración 5 de la investigación sobre JIC (2026-12-08). Scripts `pixilate/i5_llm.py`
(ajuste, r̂ y energía, en el WSL de Pixilate), `pixilate/i5_correr.sh` y
`pixilate/i5_resumen.py`; datos en `pixilate/resultados/i5/`.

## Preguntas

1. **¿JIC funciona con LLMs tal cual?** r̂ en nats por token, e_inf por token generado y
   N_inf en tokens: ¿hace falta tocar la fórmula o basta con cambiar de unidad?
2. **Base, ajuste fino o cuantizado** (punto 11): ¿cuál entra a la envolvente y con qué
   N_inf?
3. **¿FLOPs explica la energía de un LLM?** Y el modelo físico de I2, ajustado con atención
   y bert-mini, ¿predice un LLM que nunca vio?

## Montaje

| | |
|---|---|
| Modelos | Qwen2.5 0.5B y 1.5B base (Apache 2.0). Comparten tokenizador, así que "por token" es la misma unidad para los dos |
| Adaptación | base; LoRA con 1,000 y 8,000 reseñas (r = 16, α = 32, todas las proyecciones, 1 época, lote 8, lr 2e-4, 256 tokens) |
| Cuantización | bf16; int8 (LLM.int8 de bitsandbytes); nf4 (bitsandbytes, cómputo en bf16). LoRA se fusiona antes de cuantizar |
| Tarea | modelado de lenguaje sobre reseñas de IMDb, mismo corte que EO: 500 reseñas de validación y 500 de prueba (barajadas con semilla 0), 256 tokens |
| r̂ | entropía cruzada media por token, en nats |
| E_train | energía del LoRA. El preentrenamiento no cuenta: es costo hundido para quien elige, no cambia con la decisión. Cuantizar al cargar no se cobra |
| e_inf | J por token en tres regímenes: prefill (8 × 256 tokens, sin logits por posición, como en servicio), decodificación de 64 tokens con lote 1 y con lote 16 |
| Máquina | RTX 3060 de Pixilate en WSL, torch 2.11 cu128, transformers 5.27, bitsandbytes 0.50.2, kernels del Hub apagados (`USE_HUB_KERNELS=NO`) |

18 candidatos para r̂ (2 tamaños × 3 adaptaciones × 3 cuantizaciones) y 8 variantes de
ejecución para la energía (2 tamaños × 3 cuantizaciones con sdpa, más bf16 con eager). LoRA
fusionado tiene la arquitectura de la base, así que su e_inf es el de la base con la misma
cuantización.

Medición con `measure_repeated` (ventana de 2 s, calentamiento de 0.5 s), 5 repeticiones
rotando el régimen, reposo de 30 s antes de medir P_idle. P_idle 17.7 W al inicio y
16.8 W al final, con la sesión de Windows abierta (Steam, Epic, Overwolf, Spotify) y los
Bakers pausados. CV de la energía total entre 1.9 y 10.8 %.

## Resultados

### 1. r̂

| | base | LoRA 1k | LoRA 8k |
|---|---|---|---|
| 0.5B bf16 | 3.416 | 3.337 | 3.303 |
| 0.5B int8 | 3.424 | 3.344 | 3.310 |
| 0.5B nf4 | 3.575 | 3.486 | 3.453 |
| 1.5B bf16 | 3.095 | 3.022 | 3.001 |
| 1.5B int8 | 3.100 | 3.027 | 3.006 |
| 1.5B nf4 | 3.189 | 3.109 | 3.091 |

(nats por token, validación.)

- **Lo que más mueve r̂ es el tamaño** (0.30 a 0.35 nats), luego nf4 (0.09 a 0.16) y el
  LoRA (0.07 a 0.11). int8 cuesta menos de 0.01.
- **nf4 se come lo que gana el ajuste fino**: 1.5B con LoRA 8k en nf4 (3.091) queda igual
  que la base en bf16 (3.095).
- **Las diferencias son reales.** Con 500 reseñas × 256 tokens, el EE pareado contra el
  mejor es de 0.0004 a 0.002 nats, y la diferencia más chica (int8 contra bf16, 0.005)
  vale 13 EE. Con μ = 0 nada empata con el ganador.
- **Prueba:** r̂ de prueba = validación + 0.066 a 0.084 en todos los candidatos, y el orden
  se conserva (solo se cruzan 1.5B base bf16 y 1.5B LoRA 8k nf4, que en validación ya
  estaban a 0.004).

### 2. E_train

| LoRA | tokens | E_train (J) | dinámica (J) | s |
|---|---|---|---|---|
| 0.5B, 1k | 2.0e5 | 10,186 | 8,536 | 78 |
| 0.5B, 8k | 1.6e6 | 82,588 | 68,262 | 612 |
| 1.5B, 1k | 2.0e5 | 24,859 | 21,875 | 179 |
| 1.5B, 8k | 1.6e6 | 200,090 | 176,502 | 1,427 |

La energía crece lineal con los tokens vistos (×8) y ~2.4× del 0.5B al 1.5B (3× los
parámetros). El ajuste corre a 131 a 140 W, cerca del tope de 170 W: régimen de cómputo.

### 3. e_inf por token

sdpa, J por token, energía total:

| | prefill | decod. lote 16 | decod. lote 1 | lote 1 / prefill |
|---|---|---|---|---|
| 0.5B bf16 | 0.0062 | 0.133 | 1.92 | 308 |
| 0.5B int8 | 0.0129 | 0.377 | 4.88 | 380 |
| 0.5B nf4 | 0.0065 | 0.141 | 1.98 | 307 |
| 1.5B bf16 | 0.0184 | 0.216 | 3.05 | 166 |
| 1.5B int8 | 0.0257 | 0.520 | 6.21 | 242 |
| 1.5B nf4 | 0.0191 | 0.239 | 2.64 | 138 |

- **Generar un token cuesta 140 a 380 veces lo que cuesta leerlo**, con FLOPs por token del
  mismo orden. En prefill la GPU va a 140 W; decodificando con lote 1, a 45 a 68 W y la
  mayor parte del tiempo esperando: cada token lanza ~1,000 operaciones (58,000 a 75,000
  por llamada de 64 tokens) y el régimen es el limitado por CPU de I2.
- **El lote es la perilla más grande**: lote 16 cuesta 11 a 14 veces menos por token que
  lote 1. Es el mismo hallazgo de bert-mini en I2 (lote 1 cuesta 4 a 10× más), amplificado
  porque la decodificación es secuencial.
- **int8 de bitsandbytes es el peor en todo**: 2 a 2.8× la energía de bf16 y peor r̂. Es
  más lento (0.22 s por token con lote 1 contra 0.04) a menos potencia (23 a 30 W).
- **nf4 solo ahorra donde manda el tráfico de pesos**: 1.5B con lote 1, −13 % (2.64 contra
  3.05 J). Con lote 16 o en 0.5B cuesta 4 a 10 % más que bf16: el ahorro de bytes no paga
  la descuantización.
- **E3 en un LLM**: eager gasta 5 a 23 % más que sdpa. Con 256 tokens la atención es una
  parte chica del costo; la ventaja de flash de I1 (3 a 5×) crece con L.

### 4. JIC con N_inf en tokens

Candidatos con e_inf = decodificación con lote 16 (servicio por lotes). Envolvente convexa:

| N_inf (tokens) | vértices |
|---|---|
| 0 | 1.5B base, 1.5B LoRA 1k, 1.5B LoRA 8k (todos bf16) |
| 1e4 a 1e5 | entra 0.5B base |
| 1e6 | 0.5B base, 0.5B LoRA 1k, 1.5B base, 1.5B LoRA 1k, 1.5B LoRA 8k |
| 1e7 | sale 1.5B base; entra 0.5B LoRA 8k |
| 1e8 | 0.5B (base, 1k, 8k) y 1.5B LoRA 8k |

- **Con N_inf = 0 el modelo grande es gratis.** Con el preentrenamiento hundido, la base de
  1.5B cuesta 0 J y gana a toda la familia de 0.5B. El tamaño solo empieza a costar con la
  inferencia: es N_inf el que mete al 0.5B a la envolvente.
- **El ajuste fino se paga con N_inf/E_train.** E_train = N·e_inf en N* = 7.7e4 (0.5B, 1k),
  1.1e5 (1.5B, 1k), 6.2e5 (0.5B, 8k) y 9.2e5 tokens (1.5B, 8k): debajo de eso el LoRA
  cuesta más que todo su uso. Con 1e7 tokens el LoRA de 8k del 0.5B ya es casi gratis
  (E_train es 5 % del costo) y entra a la envolvente.
- **Ninguna cuantización entra con lote 16**: int8 y nf4 están dominados por bf16 (más
  energía y peor r̂).
- **Con lote 1 sí entra nf4**: 1.5B nf4 (base, LoRA 1k o LoRA 8k según N_inf) es vértice
  desde N_inf = 1e4. La cuantización es candidata según cómo se sirve, no por sí sola.

Ruta con B = 5.4e5 J (10 × la mediana de E_train), lote 16: 1.5B LoRA 8k hasta
N_inf = 1.6e6; luego LoRA 1k, base, y la familia de 0.5B hasta 4.0e6, donde ya nada cabe.

Precio sombra y empates (EE pareado de las reseñas):

| N_inf | μ (nats/token/J) | modelo único | mezcla del LP | brecha |
|---|---|---|---|---|
| 1e6 | 0 | 1.5B LoRA 8k | el mismo | 0 |
| 2e6 | 1.2e-7 | 1.5B LoRA 1k | 1.5B 1k (0.55) + 8k (0.45) | 0.009 |
| 3e6 | 1.2e-6 | 0.5B LoRA 8k | 0.5B 1k (0.52) + 1.5B 1k (0.48) | 0.118 |

- Con N_inf = 3e6, el μ del LP hace empatar a los dos vecinos de la envolvente (0.5B y
  1.5B, ambos con LoRA 1k), como en EO (I3). La regla de un EE elige el 0.5B.
- **La brecha de dualidad es grande cuando la envolvente salta de tamaño**: 0.118 nats por
  token, contra 0.009 en EO. Los tamaños de LLM son discretos y lejanos (0.5B, 1.5B), así
  que entre dos vértices hay mucho r̂ que el modelo único no alcanza.
- **En un LLM la mezcla del LP se puede servir: es un enrutador.** Mandar el 52 % de los
  tokens al 0.5B y el 48 % al 1.5B logra el r̂ del LP (3.184 contra 3.303 del mejor modelo
  único) gastando 5.55e5 J: 3.3 % más que B, porque se pagan los dos LoRA en vez de una
  lotería sobre ellos. En I3 la mezcla era un sorteo antes de entrenar; con modelos ya
  ajustados que sirven a la vez, la mezcla es reparto de consultas y la brecha se cierra
  casi entera.
- **Energía total contra dinámica invierte a int8.** Con lote 1 y solo energía dinámica,
  int8 entra a la envolvente (0.5B base int8, 1.5B LoRA int8): gasta poco por encima del
  reposo, pero 5 veces más tiempo. Contando el reposo, está dominado. Es la misma lección
  de smoking en el tutorial, ahora con un candidato que pasa de dominado a vértice.

### 5. El modelo físico de I2 fuera de muestra

Coeficientes de I2 (54 configuraciones de E3 y bert-mini, energía dinámica):
6.0 pJ/FLOP en bf16, 517 pJ/B, 1.67 mJ por operación. Predicción de las 12 variantes bf16
de I5, por llamada:

| régimen | medido (J) | modelo físico | solo FLOPs |
|---|---|---|---|
| prefill | 11 a 36 | +25 a +37 % | −8 a +38 % |
| decod. lote 16 | 92 a 190 | +44 a +60 % | −78 a −89 % |
| decod. lote 1 | 79 a 145 | +50 a +66 % | −98 a −99 % |

MAPE: modelo físico 49 %, solo FLOPs 68 %.

- **FLOPs falla por dos órdenes de magnitud justo donde está el costo de un LLM**:
  decodificar con lote 1 predice 0.7 J contra 79 a 86 J medidos (120×). En prefill (régimen
  de cómputo) acierta; ahí FIC funcionaría.
- **El modelo físico acierta el orden de magnitud en todos los regímenes** sin haber visto
  un LLM, pero sobreestima un 25 a 66 %. Casi todo el error es el término por operación:
  en decodificación, 1.36 mJ por operación alcanzarían, contra 1.67 de I2. El costo por
  lanzamiento depende de cuánto tarda el CPU en mandar cada kernel, y eso cambia con la
  pila de software (transformers + `generate` aquí, bert-mini allá).
- **Los FLOPs de las versiones cuantizadas no se pueden contar**: `FlopCounterMode` no ve
  los matmuls de bitsandbytes (cuenta 0.28 GFLOP por token en int8 y nf4 contra 1.34 en
  bf16). Contar FLOPs de un modelo cuantizado exige saber qué kernel corre. La energía
  medida no tiene ese problema.

## Respuestas

1. **JIC funciona con LLMs sin cambios**: r̂ en nats por token es la longitud de código de
   I3, N_inf en tokens es el tipo de cambio, y `LifecycleCandidate`, `budget_route`,
   `shadow_price` y `jic_ties` se usaron tal cual. Lo único nuevo es que e_inf depende del
   régimen (prefill o decodificación, y el lote) más que del modelo: elegir el régimen es
   parte de declarar el uso, como N_inf.
2. **Con el preentrenamiento hundido, el tamaño gana con poco uso y el modelo chico con
   mucho.** El LoRA vale la pena desde ~1e5 a 1e6 tokens. La cuantización de bitsandbytes
   solo entra con lote 1 (nf4 en 1.5B); int8 nunca.
3. **FLOPs no explica la energía de un LLM.** Falla por 100× en la decodificación, que es
   donde se gasta. El modelo físico de I2 da el orden de magnitud fuera de muestra (49 %
   de error); el término por operación necesita recalibrarse por pila de software.

## Limitaciones

- **El CPU no se mide.** Con lote 1 el CPU trabaja todo el tiempo lanzando kernels, así que
  la energía de decodificación está subestimada justo en el régimen donde más importa. Es
  el punto 12 (otra máquina o el CPU), que queda abierto: Windows no expone RAPL.
- **Una sola tarea y un solo dominio.** Las reseñas de IMDb están cerca del preentrenamiento
  de Qwen; en un dominio lejano el LoRA ganaría más r̂ y entraría antes.
- **Sin `torch.compile`, grafos de CUDA ni caché estático.** Atacan justo el costo por
  lanzamiento que domina la decodificación con lote 1. Son perillas de ejecución (punto 16)
  candidatas para la siguiente vuelta.
- **bitsandbytes no es la mejor cuantización para inferencia**: GPTQ, AWQ o los kernels de
  llama.cpp son más rápidos. El resultado "int8 nunca entra" es de esta implementación, no
  de la cuantización a 8 bits.
- **Generación de 64 tokens con prompt de 32**: el prefill del prompt queda dentro del costo
  de decodificación (0.2 % con lote 1, ~2 % con lote 16).
- **El preentrenamiento como costo hundido es una postura.** Quien entrena la base desde cero
  lo pagaría como E_train (Qwen2.5 vio ~18 billones de tokens); amortizado entre usuarios,
  sería E_pre/usuarios. JIC lo admite como cualquier E_train; aquí se dejó fuera porque la
  decisión estudiada es la de quien descarga el modelo.
- Una sola sesión de medición con la sesión de Windows abierta (P_idle ~17 W, estable).

## Consecuencias para JIC

- **El régimen de servicio es parte de N_inf.** Declarar "1e6 tokens" no basta: con lote 1
  cuestan 14 veces más que con lote 16, y la envolvente cambia (nf4 entra o no). Para LLMs,
  el uso declarado es (N_inf, régimen).
- **La mezcla del LP deja de ser teórica**: en servicio se implementa como enrutador, y la
  brecha de dualidad se convierte en "cuánto se gana enrutando en vez de elegir un modelo".
  Pregunta abierta: un LP que cobre E_train una sola vez por modelo usado (variable binaria
  por modelo) es el problema exacto del enrutador; es entero mixto, no LP.
- **Medir, no contar**: tanto la cuantización (FLOPs invisibles) como la decodificación
  (costo por lanzamiento) rompen los conteos. El modelo físico sirve para extrapolar y para
  explicar, no para sustituir la medición.

## Reproducir

```bash
# En Pixilate (WSL), con peft, bitsandbytes y accelerate en ~/venvs/jic:
bash pixilate/i5_correr.sh ajustes riesgo   # ~1.5 h; los adaptadores quedan en ~/jic-i5/
bash pixilate/i5_correr.sh energia          # ~18 min; pausar antes los Bakers
# En Aerilate, con resultados/i5/ copiado:
PYTHONIOENCODING=utf-8 python pixilate/i5_resumen.py [--regimen decod1|decod16|prefill]
```
