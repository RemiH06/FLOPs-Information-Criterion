# I2. El mismo modelo corrido de otra forma: la ejecución como candidato y un modelo físico de energía

Iteración 2 de la investigación sobre JIC. Medido el 2026-12-07 en Pixilate (RTX 3060).
Datos en `pixilate/resultados/i2_*`, scripts en `pixilate/i2_bert.py`,
`pixilate/i2_topes.ps1`, `pixilate/i2_ncu.py` y `pixilate/i2_resumen.py`.

## Preguntas

1. **Ejecución como candidato.** Una red ya entrenada admite varias formas de correrla
   (precisión, kernel de atención, lote, tope de potencia de la GPU), y cada una cambia la
   energía por predicción. Para el LP de JIC cada par (modelo, ejecución) es un candidato
   más: no distingue entre "otro modelo" y "el mismo modelo corrido de otra forma". ¿Entra
   alguna configuración no trivial a la envolvente convexa? ¿Cuánta frontera se gana sin
   tocar los pesos?
2. **Modelo físico.** ¿Se puede predecir la energía sin medirla, con
   `E = e_flop·FLOPs + e_byte·bytes (+ …)`? ¿Con qué error y con qué coeficientes, comparados
   con las constantes de Horowitz?

## Montaje

- **Hardware y software:** los mismos de I1: RTX 3060 de 12 GB, driver 610.88, torch 2.11
  con CUDA 12.8 en WSL 2 (Debian 13), transformers 5.27.
- **Modelo:** bert-mini (4 capas, 256 de ancho, 11.2 M de parámetros), el mejor de su
  familia en el proyecto de EO (trial 15: 2 épocas, lr 3.5e-5, 256 tokens). Se reentrenó
  en WSL con el mismo corte de IMDb (20 k de entrenamiento y 5 k de validación de la
  partición oficial, semilla 0). E_train = 4,372 J en 42 s (EO midió 4,286 J).
- **Configuraciones:**
  - Precisión: los pesos se convierten enteros a fp32, bf16 o fp16.
  - Atención: `eager` (matmul, softmax y matmul, sin fusionar) o `sdpa`.
  - Lote: 1, 32 o 256 reseñas.
  - Tope de potencia: 170 (el de fábrica), 130 o 100 W (el mínimo que acepta la tarjeta),
    puesto con `nvidia-smi -pl` desde Windows. Al final se repite 170 W como control.

  Son 18 configuraciones por tope. La sesión SSH de Pixilate es de administrador, y el
  script regresa el tope al original aunque algo falle.
- **Riesgo:** r̂ es la deviance binaria media sobre las 5 k reseñas de validación, una
  vez por precisión y atención. El lote y el tope no cambian la salida.

## Protocolo de medición

El de I1: `jic.measure_repeated` con ventana de 2 s y calentamiento de 0.5 s, 5
repeticiones por punto y orden rotado entre configuraciones. Los Bakers se pausaron.

- **Reposo:** se midió P_idle 20 s al inicio y 20 s al final de cada sesión. El inicial
  salió alto (24, 18, 15 y 15 W) porque se mide justo después de cargar seis modelos, con
  la GPU todavía en un estado de reloj alto. El final fue estable (13.1 a 13.7 W) y es el
  que se usa para la energía dinámica. La siguiente versión del script debe medir el
  reposo antes de cargar o esperar a que baje.
- **Dispersión:** el CV de la energía por ejemplo quedó entre 0.2 y 5 % en lotes de 32 y
  256, y entre 5 y 16 % en lote 1.
- **Deriva:** la sesión de 170 W del inicio y la del final coinciden con mediana de −0.1 %.
  El rango es de −9.5 a +8.3 %, y los extremos son de lote 1.

## Resultados: ejecución como candidato

**r̂ casi no depende de la ejecución.** Con los mismos pesos:

| Precisión | eager | sdpa |
|---|---|---|
| fp32 | 0.62120 | 0.62120 |
| bf16 | 0.62128 | 0.62129 |
| fp16 | 0.62122 | 0.62122 |

La accuracy va de 0.868 a 0.869. Una diferencia de 1e-4 nats está muy por debajo de
cualquier error estándar razonable de r̂ (I4).

**La energía sí depende de la ejecución.** Energía total por predicción en mJ, con el
tiempo por predicción entre paréntesis:

| Precisión, atención | Lote | 170 W | 130 W | 100 W |
|---|---|---|---|---|
| fp32, sdpa | 1 | 284 (4.46 ms) | 280 (4.44 ms) | 263 (4.47 ms) |
| fp32, eager | 256 | 77.6 (0.46 ms) | 62.9 (0.49 ms) | 54.2 (0.54 ms) |
| fp32, sdpa | 256 | 66.5 (0.39 ms) | 54.7 (0.42 ms) | 47.4 (0.47 ms) |
| bf16, eager | 256 | 32.5 (0.20 ms) | 26.9 (0.21 ms) | 21.5 (0.22 ms) |
| bf16, sdpa | 32 | 24.4 (0.20 ms) | 23.4 (0.19 ms) | 20.1 (0.20 ms) |
| bf16, sdpa | 256 | 22.0 (0.13 ms) | 17.8 (0.14 ms) | 15.0 (0.15 ms) |
| fp16, sdpa | 256 | 22.2 (0.13 ms) | 18.1 (0.14 ms) | 15.1 (0.15 ms) |

- **Cada perilla mueve la energía.** Con lote 256 y 170 W:
  - Pasar de fp32 a bf16 o fp16 la divide entre 3.
  - Pasar de eager a sdpa le quita 14 % en fp32 y 32 % en bf16.
- **El lote decide el régimen.** Con lote 1 la energía por predicción es 4 veces la de lote
  256 en fp32 y 10 veces en bf16. La GPU está a ~50 W esperando al CPU: es el régimen de lanzamiento de
  kernels que ya se vio en EO. La energía del CPU no se mide, así que la diferencia real
  es mayor.
- **El tope de potencia es la perilla que FLOPs no puede ver.** A 100 W, bf16 + sdpa +
  lote 256 gasta 31 % menos energía (de 22.0 a 15.0 mJ) y tarda 13 % más. En fp32 el
  ahorro es de 28 % con 21 % más de tiempo. Mismos pesos, mismos FLOPs, mismos bytes y la
  misma salida. En lote 1 el tope casi no cambia nada (la diferencia queda dentro del CV),
  porque la GPU nunca llega a él.

**Envolvente de JIC.** Con C = E_train + N_inf·e_inf y N_inf = 1e6, los vértices de la
envolvente convexa inferior son:

| Configuración | r̂ | C (J) | Costo relativo |
|---|---|---|---|
| bf16, sdpa, lote 256, 100 W | 0.62129 | 19,348 | 0.067 |
| fp16, sdpa, lote 256, 100 W | 0.62122 | 19,493 | 0.068 |
| fp32, sdpa, lote 256, 100 W | 0.62120 | 51,732 | 0.179 |

El costo relativo es contra la forma ingenua (fp32, sdpa, lote 1, 170 W: 288,731 J).

- Las tres son configuraciones no triviales, y las tres usan el tope mínimo.
- Las diferencias de r̂ entre ellas (hasta 9e-5 nats) son ruido de redondeo. En la
  práctica es un empate (I4), y la elección queda en bf16 o fp16 con sdpa, lote 256 y
  100 W.
- Con esos mismos pesos, la ejecución por sí sola reduce el costo de vida de 15 a 19 veces
  (de 15 veces con E_train incluido a 19 veces en e_inf).

**Cuándo importa la ejecución.** Con N_inf chico, C = E_train + N_inf·e_inf lo domina el
entrenamiento, que es igual para todas las configuraciones, y elegir la ejecución casi no
cambia nada. El umbral es N_inf ≈ E_train / e_inf ≈ 4,372 J / 0.015 J ≈ 3·10⁵
predicciones. A partir de ahí la forma de correr el modelo pesa más que lo que costó
entrenarlo.

## Resultados: modelo físico de energía

**Bytes sin contadores de hardware.** El plan era medir el tráfico de DRAM con Nsight
Compute. `ncu` está instalado en el WSL de Pixilate, pero el driver le niega los contadores
de rendimiento (`ERR_NVGPUCTRPERM`). No bastó con poner `RmProfilingAdminOnly = 0` en el
registro de Windows (dos llaves, dos reinicios), y los foros de NVIDIA no confirman que el
interruptor del Panel de control funcione en WSL.

En su lugar, la librería ganó `jic.count_torch_bytes`, la contraparte de
`count_torch_flops`. Intercepta cada operación de aten (`TorchDispatchMode`), suma los
bytes que lee y escribe, y no cobra las vistas ni las salidas que son alias de una
entrada (p. ej. dropout en evaluación). También cuenta las operaciones, que aproximan los
lanzamientos de kernel. Es el tráfico de un modelo sin fusionar y sin reuso de caché entre
operaciones:

- Un kernel fusionado (flash, efficient) cuenta solo sus entradas y salidas.
- La atención sin fusionar paga cada pasada por la matriz L×L.

Ejemplo, E3 con lote 4 y L = 4096 en forward: 129 MiB con flash contra 16.6 GiB con la
atención manual.

**Ajuste.** Los datos son 54 configuraciones:
- 36 de E3, todas en bf16, de la corrida 2 de I1.
- 18 de bert-mini a 170 W, de la primera sesión.

Se usa la energía dinámica por ejecución, con mínimos cuadrados no negativos sobre el
error relativo, porque las configuraciones van de 0.01 a 30 J. Hay un coeficiente por FLOP
para bf16/fp16 y otro para fp32: en fp32 PyTorch no usa tensor cores.

| Modelo | e_flop bf16 (pJ/FLOP) | e_flop fp32 (pJ/FLOP) | e_byte (pJ/B) | Por operación | Error dentro | Dejando uno fuera |
|---|---|---|---|---|---|---|
| FLOPs solos (FIC) | 8.4 | 40 | | | 49 % | 51 % |
| + bytes | 6.1 | 22 | 557 | | 24 % | 25 % |
| + operaciones | 6.0 | 19 | 517 | 1.7 mJ | **16 %** | **17 %** |

El error es el error porcentual absoluto medio (MAPE).

- **Cada término aporta.** Los bytes reducen el error a la mitad y las operaciones bajan a
  un tercio del de FIC.
- **El término por operación no es energía de lanzamiento.** Es el tiempo que la GPU pasa
  despierta mientras el CPU despacha: en lote 1, ~60 µs por operación a ~37 W sobre el
  reposo. Es P_static·t disfrazado, para el régimen que el CPU limita.
- **Con el tiempo medido como regresor**, la energía total se predice con 12 % de error
  (P ≈ 50 W por segundo). Pero entonces ya no se predice sin medir, porque hay que medir t.
- **Transferencia entre experimentos.**
  - Ajustado solo con bert-mini, predice E3 con 20 % de error.
  - Al revés sale 36 %, porque E3 no tiene fp32 ni régimen de lanzamiento de dónde
    aprender esos términos.

**Dónde se equivoca.** Los residuos del modelo con operaciones:
- bert-mini: entre −17 y +24 %.
- Flash y la atención manual: +8 a +15 %.
- Efficient: −19 % en forward y −39 % en entrenamiento.
- math: −31 %.

Efficient y math mueven más memoria que el mínimo que les asume el modelo sin fusionar
(efficient relee bloques; math sube los puntajes a fp32 con copias intermedias). Es la
misma brecha de I1: flash contra efficient, con el mismo conteo y hasta 1.9 veces de
energía. Cerrarla pide bytes medidos.

**Contra Horowitz.** Las constantes de Horowitz (ISSCC 2014, 45 nm) son:
- Multiplicar y sumar en fp16: ~1.5 pJ, es decir ~0.75 pJ/FLOP.
- En fp32: ~4.6 pJ, es decir ~2.3 pJ/FLOP.
- Leer 64 bits de DRAM: 1.3 a 2.6 nJ, es decir 160 a 325 pJ/B.

Lo ajustado aquí, en un chip de 8 nm, queda 8 veces arriba por FLOP y 1.6 a 3 veces arriba
por byte. No es contradicción: Horowitz cuenta solo la operación aritmética o el acceso,
mientras que el coeficiente ajustado carga con todo lo que escala con ella (decodificar
instrucciones, registros, SRAM, relojes). Además, los bytes analíticos subestiman el tráfico
real, así que e_byte absorbe la diferencia.

Lo que sí se conserva es la proporción entre precisiones: fp32 cuesta 3.2 veces bf16 por
FLOP, contra 3.1 veces en Horowitz.

## Interpretación

1. **La ejecución es una dimensión de la frontera, no un detalle de implementación.** Con
   los mismos pesos, la energía por predicción de bert-mini va de 15 a 284 mJ (19 veces) y
   r̂ no cambia más de 1e-4 nats. Para JIC esto entra sin tocar la fórmula: cada ejecución
   es un candidato del LP.
2. **El tope de potencia demuestra que FLOPs y bytes no bastan, ni siquiera juntos.** A
   100 W la GPU hace exactamente el mismo trabajo con 28 a 31 % menos energía. Ningún
   modelo de conteo lo ve, porque los conteos no cambian; cambian el voltaje y la
   frecuencia (la energía dinámica escala con V²). En el modelo físico eso se traduce en que
   e_flop y e_byte dependen del estado de potencia, y hay que ajustarlos por tope o
   modelarlos como función de la frecuencia. Es el argumento más fuerte hasta ahora a favor
   de medir Joules en vez de contar.
3. **Un modelo de conteo predice la energía con ~17 % de error en esta GPU**, contra ~50 %
   de los FLOPs solos. Alcanza para acotar candidatos antes de medirlos (p. ej. podar el
   espacio de búsqueda de Optuna), no para sustituir la medición en la decisión final: los
   errores de 20 a 40 % caen justo en los kernels que más importan comparar.
4. **El régimen de lanzamiento existe y es costoso.** En lote 1 el costo lo dominan el
   número de operaciones y el tiempo de CPU, no los FLOPs ni los bytes. Para LLMs (I5),
   donde la decodificación token por token se parece a lote 1, este término va a pesar.

## Limitaciones

- **Bytes analíticos, no medidos.** Sin reuso de L2 entre operaciones ni relecturas
  dentro de un kernel. El ajuste queda pendiente de repetirse con `ncu` si se consiguen los
  contadores (`pixilate/i2_ncu.py correr` ya está escrito).
- **El modelo físico se ajustó a 170 W.** No modela el tope de potencia (interpretación 2).
- **Solo inferencia en bert-mini.** El entrenamiento entra al modelo físico solo por E3.
- **Solo GPU.** En lote 1 la energía del CPU es parte grande del costo real y no se mide.
- **Una GPU y un modelo.** Las proporciones entre configuraciones pueden cambiar en otra
  tarjeta (punto 12 del backlog).
- **P_idle inicial contaminado.** Se usó el final; la siguiente versión del script debe
  medir el reposo antes de cargar.
- **Un 100 W bajo carga sostenida** puede comportarse distinto en corridas de horas (la
  temperatura cambia el consumo estático). Aquí cada ventana dura 2 s.

## Consecuencias para JIC

- **La librería no cambia de fórmula.** Los candidatos de ejecución entran al LP como
  cualquier otro. Hace falta un modo de nombrarlos y generarlos (producto cartesiano de
  perillas), que es trabajo de I3 junto con los cruces de N_inf: el umbral
  N_inf ≈ E_train / e_inf de arriba es un cruce de esos.
- **`count_torch_bytes` entra a la librería** como estimador de bytes y de operaciones para
  el modelo físico.
- **Para el capítulo del modelo físico:**
  - La forma `e_flop·FLOPs + e_byte·bytes + e_op·ops` sirve como estimador previo.
  - Los coeficientes son por hardware y por estado de potencia.
  - El caso FIC (solo FLOPs) es el que peor predice: 49 % de error, contra 16 % con bytes
    y operaciones.

## Reproducir

En Pixilate, dentro de WSL (repo en `/mnt/c/Users/Pixilate2/Desktop/Personal/iroFactory/31.FLOPs-Information-Criterion`):

```
~/venvs/jic/bin/python -W ignore pixilate/i2_bert.py entrenar     # pesos en ~/jic-i2/
~/venvs/jic/bin/python -W ignore pixilate/i2_bert.py riesgo
~/venvs/jic/bin/python -W ignore pixilate/i2_ncu.py analitico     # bytes y operaciones
```

En Windows, como administrador (pausar antes los Bakers):

```
powershell -NoProfile -ExecutionPolicy Bypass -File pixilate\i2_topes.ps1
```

Resumen, en cualquier máquina: `python pixilate/i2_resumen.py --n-inf 1e6`.
