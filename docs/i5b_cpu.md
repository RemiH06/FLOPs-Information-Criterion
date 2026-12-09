# I5b. CPU contra GPU: el dispositivo como candidato y el CPU en la cuenta

Iteración 5b de la investigación sobre JIC (2026-12-09, punto 12). Scripts
`pixilate/i5b_cpu.py` (paquete del CPU), `pixilate/i5b_llm.py` (r̂ en fp32 y energía con
GPU + CPU), `pixilate/i5b_correr.sh` y `pixilate/i5b_resumen.py`; datos en
`pixilate/resultados/i5b/` (`resumen.txt` con energía total, `resumen_dinamica.txt` con
la dinámica).

## Preguntas

1. **¿Cuánto falta en la energía de I5?** I5 midió solo la GPU. Mientras la GPU decodifica,
   el CPU lanza kernels: ¿cuánto pesa el paquete del CPU en e_inf?
2. **¿La elección cambia con el dispositivo?** El mismo LLM corrido en el CPU es otro
   candidato (como la ejecución de I2). ¿Entra a la envolvente, y con qué N_inf?

## Montaje

- **Energía del CPU.** El Ryzen 7 5700X de Pixilate expone el contador de energía del
  paquete (MSR `0xC001029B`). Windows no da RAPL, así que se lee con LibreHardwareMonitorLib
  sobre el driver PawnIO, desde una tarea de Windows que escribe los Joules acumulados cada
  50 ms. La carga corre en WSL y lee ese archivo al abrir y cerrar cada ventana; la
  diferencia entre ventanas de CPU y GPU quedó en 0.1 a 0.9 % y la muestra más vieja tenía
  105 ms.
- **Candidatos.** Los 18 de I5 en GPU (Qwen2.5 0.5B y 1.5B × {base, LoRA 1k, LoRA 8k} ×
  {bf16, int8, nf4}, sdpa) y 6 en CPU: el 0.5B en fp32 y en bf16 con los mismos tres
  pesos. El 1.5B en CPU quedó fuera: en fp32 pide ~6 GB y el WSL tenía ~2.7 GB libres con
  los servicios hosteados.
- **r̂.** fp32 se calculó en GPU, y se comprobó que el CPU da lo mismo: |Δ| máx 9.6e-7
  nats/token en 16 reseñas. bf16 en CPU usa el r̂ de bf16 en GPU (ver limitaciones). fp32 y
  bf16 difieren en menos de 1e-3 nats/token en los seis pesos.
- **Energía.** Protocolo de I5: prefill, decodificación con lote 1 y con lote 16, ventanas de
  3 s, 5 repeticiones rotando regímenes. Torch con los 6 hilos que ve el WSL. Cada ventana
  suma la GPU (contador de NVML) y el paquete del CPU. E_train es el de I5 (solo GPU).
- **Condiciones.** De noche, Pixilate reiniciada y sin sesión de Windows, Bakers pausados.
  P_idle del paquete: 30.8 y 31.4 W al inicio y al final (con la sesión abierta y juegos
  instalados marcaba 77 W). P_idle de la GPU: 18.8 W al inicio, justo después de cargar,
  y 9.7 W al final.
- **Descarte.** La repetición 0 de la primera variante (0.5B bf16 en GPU) fue un arranque en
  frío: su prefill tardó 3.3 s contra 0.09 s de las otras cuatro. Se descarta en el resumen.

## Resultados

### 1. El CPU es la mitad de la energía de un LLM chico en GPU

Mientras la GPU decodifica, el paquete del CPU consume de 55 a 74 W, con 31 W en reposo.
Su parte del e_inf total:

| régimen | parte del CPU | e_inf total ÷ e_inf de I5 (solo GPU) |
|---|---|---|
| decodificación, lote 1 | 48 a 76 % | 1.97 a 4.5 |
| decodificación, lote 16 | 46 a 75 % | 1.9 a 4.1 |
| prefill | 26 a 43 % | 1.3 a 1.9 |

La parte de GPU sola repite I5 entre 0.86 y 1.10 veces, aunque son sesiones distintas. int8
de bitsandbytes es el peor caso (×4.5), porque descuantiza en kernels chicos y el CPU no
descansa. Contar solo la GPU subestimaba e_inf de 2 a 4 veces en la decodificación. Es la
limitación principal de I5, y ahora está medida.

### 2. La envolvente de I5 rehecha

- **Decodificación con lote 1.** Desde N_inf = 1e3, el 0.5B de la envolvente es el que corre
  en el **CPU en bf16**, en vez del de GPU. Con N_inf alto quedan los tres pesos del 0.5B
  en CPU, más el 1.5B LoRA 8k en GPU. Con presupuesto B = 5.4e5 J: el 1.5B en GPU (LoRA 8k,
  LoRA 1k, base) hasta N_inf ≈ 9e4, y después el 0.5B en CPU hasta 1.1e5. Con μ en
  N_inf = 1e5, el LP mezcla 0.5B LoRA 1k en CPU (63 %) y 1.5B LoRA 1k en GPU (37 %), con
  brecha de 0.117 nats/token.
- **Decodificación con lote 16 y prefill.** Ningún candidato de CPU entra para ningún N_inf
  entre 0 y 1e8. El CPU cuesta 4 veces lo de la GPU por token con lote 16 y 19 veces en
  prefill. Al sumar el CPU, en lote 16 entra el 0.5B nf4 en GPU con N_inf bajo, porque ahora
  cuesta igual que bf16.
- **Energía dinámica.** Mismas conclusiones por régimen.

### 3. CPU contra GPU con los mismos pesos: decide el régimen, no N_inf

Un candidato de CPU y otro de GPU con los mismos pesos comparten E_train. Por eso
N* = ΔE_train / Δe_inf no existe: uno de los dos es más barato para todo N_inf, y el
cruce de N_inf entre dispositivos no aparece con los mismos pesos. Lo que decide es el
régimen de servicio, que ya es parte del uso declarado desde I5:

| 0.5B, J/token | CPU bf16 | CPU fp32 | GPU bf16 | CPU/GPU |
|---|---|---|---|---|
| decodificación, lote 1 (total) | 4.76 (CV 4.7 %) | 9.87 | 4.89 (CV 6.6 %) | 0.97 |
| decodificación, lote 1 (dinámica) | 2.28 | 4.46 | 2.86 | 0.80 |
| decodificación, lote 16 | 1.80 | 1.35 | 0.35 | 3.9 |
| prefill | 0.88 | 0.18 | 0.009 | 19 |

- **En lote 1, CPU y GPU empatan en energía total.** El 3 % de diferencia cae dentro del
  CV de ambos. En energía dinámica el CPU sale 20 % más barato con el P_idle medio de la
  GPU (14.2 W). Con ese valor, la parte de GPU del candidato de CPU queda negativa, así que
  14.2 W es demasiado. Con el P_idle final (9.7 W), que es el de la GPU sin trabajo durante
  los candidatos de CPU, el CPU queda 17 % más barato (2.54 contra 3.07 J/token).
  En energía total, la que cuenta la máquina entera, la entrada del CPU a la envolvente en
  lote 1 es un empate, no una victoria; sin el reposo, el CPU gana.
- **bf16 en el Zen 3 depende del régimen.** El 5700X no tiene bf16 nativo. Al decodificar
  (limitado por memoria) bf16 cuesta la mitad que fp32 porque mueve la mitad de bytes. En
  prefill (limitado por cómputo) cuesta 5 veces más porque emula la aritmética. Es el
  argumento de I2 en otro dispositivo: el número de FLOPs no cambia y la energía sí, según
  qué limita.
- **Sí hay cruces entre tamaños.** El 0.5B en CPU contra el 1.5B en GPU cruza en JIC (con
  el μ de N_inf = 1e5) entre 1e4 y 1.5e5 tokens. En costo puro cruza entre 8e3 y 7e4 tokens
  cuando el 0.5B lleva un LoRA más caro. Es el mismo cruce de tamaño de I5, ahora con el 0.5B
  servido desde el CPU.

### 4. La GPU en reposo también cuenta

Cuando el candidato corre en CPU, la GPU sigue encendida, a 9.7 a 10 W (0.53 J/token en
la decodificación con lote 1 en bf16). La energía total es la de la máquina, no la del
dispositivo que trabaja: un servidor sin GPU no pagaría esos 10 W. Aquí, como la máquina es
una sola, cuentan.

## Qué cambia para JIC

- Nada en la fórmula: el dispositivo es una ejecución más del LP, como la precisión o el
  tope de potencia en I2.
- **La frontera del sistema importa más que el modelo físico.** Contar o no el CPU
  multiplica e_inf de 2 a 4 en la decodificación; en I2, el modelo físico erraba 17 %. La
  primera decisión al aplicar JIC es qué se mide (GPU, paquete, máquina, reposo incluido o
  no), y hay que declararla como B y N_inf.
- La energía de I5 sin CPU vale como comparación entre candidatos en GPU, no como e_inf
  absoluto.

## Limitaciones

- **La potencia del paquete en Zen 3 es una estimación del SMU**, no una medición eléctrica.
  No hay medidor de enchufe para calibrarla.
- **La DRAM no se mide.** RAPL de DRAM no existe en Zen 3 de escritorio; el tráfico de la
  memoria del sistema queda fuera, y pesa más en los candidatos de CPU.
- **WSL ve 6 de los 16 hilos del CPU** (`.wslconfig`). Con los 16, el CPU iría más rápido y
  la potencia sería mayor; la energía por token puede bajar o subir. Los candidatos de CPU
  están medidos en esa configuración, no en la mejor posible.
- El r̂ de bf16 en CPU es el de bf16 en GPU. fp32 sí se verificó igual entre dispositivos.
- E_train es solo de GPU: el CPU no se midió al ajustar los LoRA en I5. En I6 sí se mide
  (30 a 50 % adicional a la GPU en entrenamiento).
- Una sola sesión. La GPU llegó con 18.8 W de P_idle tras cargar los modelos y terminó en
  9.7 W, lo que mueve la energía dinámica. La total no depende de P_idle.
- El 1.5B no se corrió en CPU por memoria del WSL.
- Los servicios del WSL (Docker con Neo4j, OSRM, Open WebUI y otros) siguen dentro de los
  31 W de reposo.
