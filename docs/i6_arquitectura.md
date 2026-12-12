# I6. Elegir la arquitectura de un LLM en Joules, sin entrenar cada candidata

Iteración 6 de la investigación sobre JIC (2026-12-09 a 2026-12-12). Scripts
`pixilate/i6_llm.py` (entrenamiento), `pixilate/i6_inferencia.py` (e_inf),
`pixilate/i6_resumen.py` (fases a y b) y `pixilate/i6_eleccion.py` (fases c y d); datos en
`pixilate/resultados/i6/` (`resumen*.txt`, `resumen_b.txt`, `eleccion.txt`).

> **Borrador.** Falta medir e_inf de las cuatro arquitecturas nuevas de la fase (d). Lo que
> depende de eso está marcado con **[PENDIENTE]**.

## Preguntas

1. **¿Se puede predecir el costo y el riesgo de un LLM antes de entrenarlo?** En las
   iteraciones anteriores cada candidato se entrenó y se midió. Con LLMs eso es
   justo lo que no se puede pagar.
2. **¿JIC elige con las predicciones lo mismo que con las mediciones?**
3. **¿Contar FLOPs basta para elegir arquitectura?** Hipótesis: compartir cabezas de K/V
   (GQA) casi no mueve los FLOPs, pero sí la energía de decodificar.

A diferencia de I5, los modelos se entrenan desde cero. E_train deja de ser un costo hundido
y aparece el balance completo: grande y poco entrenado, chico y muy entrenado, o barato de
usar.

## Montaje

| | |
|---|---|
| Modelos | `LlamaConfig` de transformers desde cero, embeddings atados, cabezas de 64 dimensiones, MLP de 8/3·d |
| Datos | TinyStories, BPE propio de 8,192 piezas, contexto de 256 tokens |
| Entrenamiento | AdamW con coseno, lr 1.5e-3·√(512/d), lote de 128 secuencias, bf16, una sola época sin repetir texto, semilla 0 |
| r̂ | entropía cruzada en nats por token sobre 1M de tokens de validación. También la precuencial: la pérdida de cada lote antes de actualizar, que es la longitud de código de I3 |
| E_train | contador de NVML más paquete del CPU (I5b), solo en los pasos de entrenamiento |
| e_inf | J por token (GPU + paquete): prefill de 8 × 256, y generación de 64 tokens con 32 o 960 de contexto y lotes de 1, 16 y 64. Tres repeticiones |
| Máquina | RTX 3060 de Pixilate en WSL, transformers 5.27, sin sesión de Windows y con los Bakers pausados en las noches de medición |

Las corridas se nombran por capas, ancho, cabezas de K/V y tokens: L8-d384-kv2-D200M. Sin
`kv`, todas las cabezas tienen su propio K/V (MHA). N son los parámetros sin embeddings.

| Fase | Qué se corrió | Para qué |
|---|---|---|
| (a) | 15 MHA: 5 tamaños (0.8 a 25.3M) × 25, 75 y 200M tokens | ley de r̂ y modelo de E_train |
| (b) | 4 GQA a 75M tokens, y e_inf de 9 arquitecturas | efecto de GQA y modelo de e_inf |
| (c) | nada: predicciones sobre una rejilla | elegir sin entrenar |
| (d) | 6 corridas que pidió (c), hasta 85M de parámetros | comparar lo predicho con lo medido |

## Resultados

### 1. La ley de r̂

Con la forma de Hoffmann et al. (2022), ajustada al r̂ final de las 15 MHA:

```
r̂(N, D) = 0.554 + 4.63 / N^0.102 + 1.32e5 / D^0.706
```

- **Error dejando una corrida fuera:** 0.037 nats de media y 0.16 de máximo. El peor caso es el
  modelo más chico, L4-d128: con 200M tokens ya se saturó y la ley lo pone 0.12 nats
  mejor de lo que es.
- **El exponente de N está mal identificado.** Con las 17 MHA, incluida la de 85M, α queda en
  0.092, pero se mueve de 0.062 a 0.229 según qué corrida se quite. La ley sirve para
  interpolar y para la extrapolación que se probó aquí; su α no se puede comparar con el de
  otros trabajos.
- **Validación contra precuencial.** r̂ precuencial queda 0.21 a 0.79 nats arriba, más con pocos
  tokens, y ordena casi igual (Spearman 0.95). Como cobra también el inicio del
  entrenamiento, su envolvente prefiere corridas más largas.

### 2. La energía no es proporcional a los FLOPs

| Modelo | E_train, GPU + CPU (15 MHA) | e_inf, solo GPU (9 arquitecturas) |
|---|---|---|
| FLOPs solos | 30 % | 66 % |
| FLOPs + bytes | no se probó | 46 % |
| Completo: FLOPs + pasos·capas al entrenar; FLOPs + bytes + operaciones al inferir | 3.6 % | 6.7 % |

(Error relativo medio fuera de muestra: dejando una corrida fuera en E_train y una
arquitectura fuera en e_inf.)

- **Entrenar** cuesta 16 pJ por FLOP más 3.4 J por paso y capa. Ese segundo término es 19 a 67 %
  de la energía de GPU, más en los modelos chicos. Por eso los GFLOP por Joule suben de 30 a
  69 con el tamaño.
- **Inferir** cuesta, en la GPU, 4.0 pJ por FLOP, 548 pJ por byte y 1.30 mJ por operación. Los
  coeficientes de I2, medidos con atención aislada y bert-mini, predicen estos modelos con
  20 % de error sin reajustar nada.
- **Con lote 1, generar un token cuesta 0.7 a 1.35 J casi sin importar el tamaño**, con modelos
  que difieren 30 veces en parámetros. Domina el costo fijo de lanzar operaciones, y 62 a 71 % de
  esa energía es del CPU.
- **La elección cambia.** Con las 15 MHA y N_inf = 0, la envolvente en Joules incluye L8-d256-D75M
  y la de FLOPs pone en su lugar L6-d192-D200M.

### 3. GQA: los FLOPs casi no lo ven, los bytes exageran

Cociente GQA / MHA por token:

| Al decodificar | FLOPs | bytes | energía total |
|---|---|---|---|
| 960 tokens de contexto, lote 16 o 64 | 0.90 a 0.93 | 0.15 a 0.38 | 0.69 a 0.85 |
| 32 tokens de contexto, lote 1 o 64 | 0.87 a 0.91 | 0.42 a 0.87 | 0.90 a 1.12 |

(La primera fila descuenta el prefill.)

- **La hipótesis se cumple solo donde la caché pesa.** Con contexto largo la energía baja 15 a
  31 %, dos a cuatro veces lo que bajan los FLOPs. Con contexto corto la diferencia queda dentro del
  ruido (CV mediano de 6.5 %, máximo de 25 %).
- **La energía baja menos que los bytes porque lo demás no cambia.** El número de operaciones es
  idéntico con GQA y con MHA. En d512 con lote 64 y 960 de contexto, la GPU pasa de 41.1 a 26.4
  mJ por token (kv1), mientras el CPU se queda en 16 a 18.
- **No es por copiar la caché.** Se revisó la ruta que usa transformers: `generate` llega a la
  atención sin máscara y usa siempre la versión nativa de GQA, sin `repeat_kv`. Lo que haga el
  kernel por dentro no se ve desde PyTorch.
- **En r̂ cuesta poco.** A 75M tokens, GQA queda 0.002 a 0.009 nats peor con 9 a 14 % menos
  E_train. A 200M, L8-d384-kv2 queda 0.004 mejor con 3 % menos y L8-d512-kv1 0.005 peor con
  12.5 % menos. Es una semilla por corrida, así que el signo de diferencias de este tamaño no
  está establecido.

### 4. Elegir sin entrenar

FLOPs, bytes y operaciones de inferencia salen de una forma cerrada en la arquitectura, con
error de 0.6 % o menos en arquitecturas que no se usaron para ajustarla. Con eso, r̂, E_train y
e_inf se predicen para cualquier combinación de capas, ancho y K/V.

Se predijo cada una de las 19 corridas de (a) y (b) con los modelos ajustados sin ella y sin la
e_inf de su arquitectura:

| | error medio fuera de muestra |
|---|---|
| r̂ | 0.031 nats |
| E_train | 3.7 % |
| e_inf | 5 a 8 % según el régimen |

**JIC elige lo mismo con lo predicho que con lo medido en 31 de 45 casos** (3 regímenes ×
3 valores de N_inf × 5 presupuestos). De los 14 fallos:

- En 7, lo elegido cabe en B pero es peor, por 0.03 a 0.23 nats. En 4 es L4-d128-D200M, el modelo
  saturado que la ley cree mejor; en 3 es L6-d192-D200M.
- En los otros 7, lo elegido se pasa de B, entre menos de 1 % y 10 %, porque la energía se
  subestimó.

**La ley no ve la forma.** Solo depende de N, así que a igual N no distingue ancho de profundo,
mientras la energía cobra cada capa. Sin restricción, la elección cae siempre en 4 capas. Por
eso la rejilla se limitó a d/capas entre 32 y 64, lo medido en (a). Aun así gana seguido lo más
ancho permitido.

### 5. Lo predicho contra lo medido

(c) pidió estas corridas y los modelos no las vieron:

| Corrida | r̂ predicho | r̂ medido | E_train predicho (kJ) | medido (kJ) |
|---|---|---|---|---|
| L4-d256-kv2-D100M | 1.871 | 1.839 | 90.3 | 91.6 |
| L4-d256-D200M | 1.748 | 1.738 | 185.5 | 202.5 |
| L6-d384-kv2-D100M | 1.754 | 1.737 | 184.8 | 194.2 |
| L8-d384-kv2-D200M | 1.614 | 1.574 | 473.5 | 492.9 |
| L8-d512-kv1-D200M | 1.566 | 1.538 | 664.1 | 627.3 |
| L12-d768-D200M | 1.458 | 1.449 | 1,976.7 | 1,799.8 |

- **Los errores fuera de muestra se sostienen.** 0.023 nats de media en r̂ (máximo 0.040) y 5.7 %
  en E_train (máximo 9.2 %). L12-d768 tiene 3.4 veces los parámetros del mayor modelo del ajuste.
- **El error de r̂ es un sesgo.** En las seis corridas la ley predijo de más. Un sesgo parejo no
  cambia el orden entre candidatos, pero sí el r̂ que se promete.
- **Con FLOPs solos, el error de E_train sube a 20 %**, y a L12-d768 le asigna 56 % más energía de
  la que gastó. Elegir así descarta los modelos grandes por un costo que no tienen.

**¿Acertó la elección?** A medias:

- **B = 91 kJ.** La elegida, L4-d256-kv2-D100M, es vértice de la envolvente medida. Costó 91.6 kJ, así
  que con B estricto no cabe por 0.7 % y la mejor medida sería L6-d192-D75M, 0.10 nats peor.
- **B = 186 kJ.** La elegida, L4-d256-D200M, y su rival, L6-d384-kv2-D100M, difieren en 0.001 nats: un
  empate, como predecía la ley (0.006). Las dos se pasan de B (202.5 y 194.2 kJ) y la rival
  es la más barata. Que convenga lo ancho no quedó demostrado.

Con las 25 corridas y N_inf = 0, 5 de los 8 vértices de la envolvente son de la fase (d). Las dos
GQA de 200M desplazan a sus MHA.

**[PENDIENTE]** e_inf predicha contra medida en L4-d256, L4-d256-kv2, L6-d384-kv2 y L12-d768, y la
envolvente de las 25 con N_inf > 0. La pregunta abierta es si las GQA de 200M se quedan en la
envolvente cuando el uso pesa: en (b) salían con N_inf ≥ 1e7, pero se comparaban con MHA de
200M teniendo solo 75M.

## Qué cambia para JIC

- **Nada en la fórmula.** r̂ y C pueden ser predichos en vez de medidos, y el LP es el mismo.
- **El presupuesto necesita margen.** Con un error de energía de 4 a 6 %, elegir justo en B a
  veces se pasa: así fueron 7 de los 14 fallos de (c) y las dos elecciones de (d). Es el caso de I4 con incertidumbre en C en lugar de
  en N_inf: la versión probabilística usa un cuantil de C.
- **Los empates importan más que el ganador.** Elegida y rival suelen quedar a menos de 0.01 nats,
  por debajo del error de la ley (0.02 a 0.04). La salida útil es el conjunto de
  arquitecturas empatadas, y la regla de I4 toma la más barata.
- **FLOPs no basta, y bytes tampoco.** FLOPs no ve GQA y encarece los modelos grandes; bytes
  exagera el ahorro. Hace falta el término por operación.

## Limitaciones

- **Una semilla por corrida.** Las diferencias menores a ~0.01 nats (GQA contra MHA, elegida contra
  rival) no están resueltas.
- **Un solo corpus, sintético y fácil**, con 256 tokens de contexto. La ley no se traslada a otros
  datos. Los modelos de energía dependen de la máquina y del software, no del corpus.
- **Las mediciones con 960 tokens usan posiciones que el modelo no vio al entrenar.** Valen para la
  energía, no para la calidad del texto.
- **E_train no incluye** preparar los datos, la validación ni las corridas usadas para ajustar los
  modelos. El costo de buscar con JIC no se descuenta de B.
- **El término por operación depende de la implementación.** `generate` de transformers lanza unas
  2,300 operaciones por capa para 64 tokens; un servidor con kernels compilados tendría otro.
- **El CPU de L12-d768** perdió un tramo de lectura (8,788 de 9,388 s) y se escaló por tiempo.
- **Energía en varias noches.** Las MHA de (a) y las GQA se midieron en sesiones distintas.
- La potencia del paquete es una estimación del SMU y la DRAM no se mide (I5b).
- **Literatura sin revisar a fondo.** Falta comparar con las leyes de escala que incluyen el costo de
  inferencia (Sardana et al., arXiv 2401.00448, por verificar) antes de afirmar qué es nuevo.
