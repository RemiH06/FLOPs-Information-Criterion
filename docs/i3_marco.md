# I3. El marco: de FIC a la forma general, MDL con recursos y análisis sobre la envolvente

Iteración 3 de la investigación sobre JIC (2026-12-08). Es teoría y librería, sin GPU. El
código está en `jic/analysis.py` y `jic/tests/test_analysis.py`. Los números de la
sección 3 salen de los resultados del proyecto de Estimación Óptima (EO).

Tiene tres partes:

1. Cómo se llegó a la fórmula: FIC, JIC v1, JIC v2 y la forma general con K recursos.
2. De dónde sale la fórmula: MDL predictivo con un presupuesto de recursos.
3. Qué se puede decir sobre la envolvente: dualidad, rangos de μ, ruta de N_inf y cruces.

Notación: hay m candidatos ya medidos. El candidato i tiene riesgo $\hat r_i$ (deviance
media de validación, en nats por ejemplo), energía de entrenamiento $E_i$ (J), energía
por predicción $e_i$ (J) y costo de ciclo de vida $C_i = E_i + N_{\inf}\,e_i$. El
presupuesto es $B$ (J).

---

## 1. De FIC a la forma general

Cada cambio respondió a una de tres reglas:

- Ningún peso sin justificación.
- El orden de los modelos no cambia con las unidades.
- Lo anterior queda como caso particular, no se descarta.

### 1.1 FIC: castigar el cómputo

La idea inicial fue imitar a AIC, que castiga parámetros, y castigar además los FLOPs $F$:

$$\mathrm{FIC} = -2\log L + \alpha\Big[\lambda\log F + (1-\lambda)\frac{F}{S}\Big] + \beta k,
\qquad \alpha = 5,\ \beta = 0.5,\ \lambda = 0.3,\ S = 10^6.$$

Una auditoría encontró tres problemas.

**El nombre ya existía.** FIC es el Focused Information Criterion (Claeskens y Hjort,
2003).

**S rompe la invariancia de escala.** El término $\lambda\log F$ se recorre por una
constante al cambiar de unidad, igual para todos los modelos, y eso no altera el orden.
El término $F/S$, en cambio, se reescala, y su peso relativo frente a la deviance
depende de la unidad. Con dos modelos y el mismo $k$:

| | $-2\log L$ | $F$ | FIC con $F$ en FLOPs | FIC con $F$ en MFLOPs |
|---|---|---|---|---|
| A | 1000 | $10^8$ | 1377.6 | **1006.9** |
| B | 1300 | $10^6$ | **1324.2** | 1300.0 |

En FLOPs gana B y en MFLOPs gana A. Un criterio cuyo ganador depende de si los FLOPs se
cuentan en unidades o en millones no sirve para seleccionar.

**βk domina.** Una red con $10^6$ parámetros suma $5\times10^5$ al criterio, contra una
deviance de miles. FIC terminaba ordenando por tamaño de modelo.

### 1.2 JIC v1: precios con significado

Se quitaron los pesos libres:

$$\mathrm{JIC}_1 = D + \log F + \mu E + 2k.$$

- **$\log F$ sin coeficiente**, como en la complejidad $Kt$ de Levin. Reescalar $F$ suma
  $\log c$ a todos los modelos y el orden no cambia.
- **$\mu E$ con μ como precio sombra** de un presupuesto $E \le B$. Fue el primer paso hacia
  el Lagrangiano. Se estimaba con la pendiente de la frontera entre los dos vecinos que
  encierran a $B$.
- **$2k$ de AIC** en lugar de un $\beta$ arbitrario.

Quedaban tres fallas:

- **$2k$ contaba doble.** Es la corrección de sesgo de la deviance de *entrenamiento*, y con
  deviance de validación sobra; además, en una red $k$ no son los grados de libertad
  efectivos.
- **$\log F$ no pesaba.** Valía unos 20 nats contra miles de la deviance. La sección 2.4
  explica por qué es de esperarse: en $Kt$, $\log t$ se compara con la longitud de todo el
  mensaje, no con la de un ejemplo.
- **μ dependía de n.** Como $D$ sumaba sobre los $n$ ejemplos de validación, μ cambiaba con
  el tamaño de validación.

### 1.3 JIC v2: todo sale del problema

Se planteó la selección como optimización con presupuesto y se tomó su Lagrangiano:

$$\min_i \hat r_i \ \text{ s.a. } C_i \le B
\quad\Longrightarrow\quad
\mathrm{JIC}(i) = \hat r_i + \mu\,C_i,\qquad C_i = E_i + N_{\inf}\,e_i.$$

- **$\hat r$ es deviance por ejemplo** en validación: sin $2k$ y sin depender de $n$. Si solo
  hay deviance de entrenamiento, $\mathrm{AIC}/n = (D_{\text{train}} + 2\,df)/n$ hace de
  $\hat r$ (`aic_risk`).
- **Los FLOPs salen de la fórmula** y pasan al modelo de energía,
  $e_{\text{flop}}F + e_{\text{byte}}\,\text{bytes} + e_{\text{op}}\,\text{ops}$ (I2).
- **μ es la variable dual del LP relajado**, no una pendiente local. De ahí salen la
  holgura complementaria, la envolvente convexa y la brecha de dualidad (sección 3).
- **$N_{\inf}$ entra** porque un modelo se entrena una vez y se usa muchas.

### 1.4 Forma general

Con K recursos acotados, cada uno con su presupuesto, el mismo Lagrangiano da

$$\mathrm{JIC}(i) = \hat r_i + \sum_{k=1}^K \mu_k\,C_{ki},\qquad
\mu = \text{duales de } \min_{q\in\Delta}\ \sum_i q_i\hat r_i\ \text{ s.a. }\ \sum_i q_i C_{ki} \le B_k.$$

Cada recurso conserva sus unidades y su $\mu_k$ (nats por ejemplo por unidad del
recurso), así que no hace falta convertir uno en otro. Está en la librería desde el
2026-12-07 (`shadow_prices`).

### 1.5 Casos particulares

| Caso | Qué queda |
|---|---|
| Presupuesto que sobra ($\mu = 0$) | Elegir el menor riesgo de validación |
| $\mu = 0$ y $\hat r = (D_{\text{train}} + 2\,df)/n$ | AIC dividido entre $n$ |
| $N_{\inf} = 0$ | Análisis de entrenamiento |
| $E = 0$ (modelo ya entrenado) | Solo inferencia: elegir cómo correrlo (I2) |
| Energía $= e_{\text{flop}}F$ ($e_{\text{byte}} = e_{\text{op}} = 0$) | La idea de FIC (`fic_as_special_case`) |
| $K = 1$ con $C = E + N_{\inf}e$ | La fórmula de 1.3 |
| $K = 2$ con $(E, N_{\inf}e)$ | Presupuestos separados de entrenamiento e inferencia |

El caso FIC es el que peor predice la energía: 49 % de error medio con FLOPs solos,
contra 17 % al sumar bytes y operaciones (I2). En el caso extremo de I1, FlashAttention
cuenta 16.7 % más FLOPs que la atención sin fusionar y gasta de 3 a 4 veces menos
energía. Por eso FIC queda como caso límite y no como aproximación recomendada.

---

## 2. MDL con recursos

La pregunta de esta sección: ¿por qué $\hat r$ de validación sin término de parámetros, y
por qué el costo entra lineal y no en logaritmo como en $Kt$? Las dos respuestas salen de
leer la selección como compresión.

### 2.1 El riesgo es longitud de código

Un modelo con distribución predictiva $p_m(y\mid x)$ codifica una etiqueta $y$ con
$-\ln p_m(y\mid x)$ nats (Shannon; la codificación aritmética lo alcanza con a lo más un
par de bits de sobra por mensaje completo). La longitud media por ejemplo en validación es

$$\hat\ell(m) = \frac1n\sum_{t=1}^n -\ln p_m(y_t\mid x_t),\qquad \hat r(m) = 2\,\hat\ell(m).$$

`binary_risk` y `categorical_risk` son exactamente $2\hat\ell$. En `gaussian_risk` la
densidad se discretiza con una resolución $\delta$, que suma la misma constante
$-\ln\delta$ a todos los modelos y no cambia el orden. El factor 2 tampoco cambia el
orden: solo hace que el μ en unidades de deviance valga el doble que en nats de código.

### 2.2 Por qué no hay término de parámetros

El MDL de dos partes paga $L(\theta)$ por describir los parámetros, y de ahí salen
penalizaciones como $\frac k2\ln n$ (BIC) o $k$ (AIC en nats). El MDL predictivo o
precuencial (Rissanen 1984; Dawid 1984) no la paga. Codifica cada dato con el modelo
aprendido de los anteriores, y el decodificador reconstruye ese modelo corriendo el mismo
algoritmo de aprendizaje sobre lo que ya decodificó. La longitud total sigue siendo la de
un código válido (cumple Kraft) sin haber descrito $\theta$.

Entrenar y luego validar es la versión por bloques:

- El bloque de entrenamiento se codifica con un código fijo, igual para todos los
  candidatos. Es una constante y no entra a la comparación.
- El bloque de validación se codifica con el modelo entrenado en el primero. Cuesta
  $n\,\hat\ell(m)$.

Así, $\hat r$ es (salvo el factor $2/n$) la parte que varía de una longitud de código
precuencial válida. El costo de los parámetros ya está dentro: un modelo que sobreajusta
codifica mal la validación. Esa es la justificación de MDL para que $2k$ saliera en la v2,
y la misma que da Akaike por otro camino: el término de parámetros corrige el optimismo de
la deviance de entrenamiento y sobra cuando la deviance es de datos no vistos.

### 2.3 El decodificador paga energía

Decodificar el código precuencial tiene un costo físico:

- reconstruir el modelo es entrenarlo: $E_{\text{train}}$;
- decodificar cada etiqueta exige evaluar $p_m(\cdot\mid x)$: $e_{\inf}$ por predicción.

Decodificar $N_{\inf}$ etiquetas cuesta entonces $C = E_{\text{train}} + N_{\inf}\,e_{\inf}$,
el costo de ciclo de vida de JIC. El MDL con recursos es el problema de elegir el código
más corto cuyo decodificador cabe en el presupuesto:

$$\min_m\ \hat\ell(m)\quad\text{s.a.}\quad C_k(m) \le B_k,\ k = 1,\dots,K.$$

Su Lagrangiano es $\hat\ell(m) + \sum_k \lambda_k\,(C_k(m) - B_k)$. Para presupuestos fijos,
minimizarlo en $m$ es minimizar $\hat\ell + \sum_k\lambda_k C_k$; al multiplicar por 2 queda
JIC con $\mu_k = 2\lambda_k$.

Dos precisiones:

- **El objetivo es por ejemplo y la restricción es total.** La longitud total para
  $N_{\inf}$ etiquetas es $N_{\inf}\hat\ell$. Optimizar la total o la media da el mismo
  modelo; solo cambia la escala del multiplicador. Se usa la media para que μ no dependa
  de $n$ (sección 1.2) y quede en nats por ejemplo por J.
- **El decodificador es una lectura, no el despliegue literal.** En la práctica el modelo se
  entrena una vez y se envían los pesos. Lo que la lectura justifica es la parte de riesgo
  ($\hat r$ sin $L(\theta)$). La parte de costo es la de un problema de decisión con
  presupuesto: el costo físico de toda la tubería que produce las predicciones. Si se
  quisiera contar el envío de pesos, sería otro candidato: el mismo modelo con
  $L(\theta)$ sumado a la longitud y $E_{\text{train}}$ fuera del costo del receptor.

### 2.4 Por qué lineal y no logaritmo: Kt, el speed prior y el presupuesto

Levin define $Kt(x) = \min_p\{|p| + \log t(p)\}$. El logaritmo sale de la búsqueda
universal: si todos los programas corren en paralelo y el programa $p$ recibe una fracción
$2^{-|p|}$ del tiempo, $p$ termina tras $t(p)\,2^{|p|}$ pasos, y el logaritmo de eso es
$|p| + \log t(p)$. El speed prior de Schmidhuber (2002) tiene la misma forma: el costo es
el tiempo de *encontrar* el programa por búsqueda, pagado una vez y convertido a la moneda
de la longitud de código por el exponente.

JIC responde a otra pregunta: el modelo ya se encontró (la búsqueda la hace Optuna y no
entra a la comparación), se va a correr $N_{\inf}$ veces y hay un presupuesto. El
multiplicador de una restricción lineal en el costo entra lineal en el Lagrangiano. Las dos
formas son consistentes, cada una en su problema:

| | Kt / speed prior | JIC |
|---|---|---|
| Qué cuesta | Encontrar el programa | Entrenar una vez y correr $N_{\inf}$ veces |
| Cómo entra | $\log t$, sin precio | $\mu\,C$, con μ del presupuesto |
| Contra qué se compara | La longitud de todo el mensaje | La longitud por ejemplo |

La última fila explica por qué el $\log F$ de la v1 no pesaba. En $Kt$, $\log t$ compite
con la longitud de todo el mensaje. Por ejemplo, sería $(\log t)/n$, que con miles de
ejemplos es casi cero. La v1 lo sumaba a una deviance total, donde 20 nats contra miles es
ruido, y si se hubiera pasado a por ejemplo habría desaparecido. Quitarlo y llevar los
FLOPs al modelo de energía es lo que la derivación pide.

### 2.5 Mezclas y la brecha de dualidad en términos de código

El LP de JIC mezcla candidatos con pesos $q$. En términos de código, la mezcla factible es
**elegir el modelo al azar** con probabilidades $q$ antes de entrenar. La longitud esperada
es $\sum_i q_i\hat\ell_i$ y el costo esperado $\sum_i q_i C_i$, ambos lineales, así que el LP
describe exactamente esa estrategia.

Otras dos mezclas no son la del LP:

- **Repartir el tiempo** (entrenar ambos y usar cada uno en una fracción de las
  predicciones) cuesta $E_a + E_b + N_{\inf}(q\,e_a + (1-q)\,e_b)$: paga los dos
  entrenamientos.
- **La mezcla bayesiana** $p = \sum_m w_m p_m$ corre todos los modelos en cada predicción.

Las dos son candidatos legítimos por derecho propio (un ensamble es un candidato más con su
propio $\hat r$ y su propio $C$), pero no son el relajamiento del LP.

La brecha de dualidad es, entonces, lo que cuesta comprometerse con un solo modelo en vez
de sortear entre dos. Solo se puede cumplir la mezcla del LP en valor esperado, y por eso la
librería reporta el mejor modelo único y su brecha.

### 2.6 Qué recursos llevan precio

La forma general admite cualquier recurso que se acumule de forma aditiva en el LP:
energía de entrenamiento, energía de inferencia, tiempo, dinero. La memoria pico no es
de esos: un modelo que no cabe en la VRAM no se puede correr ni una vez, sin importar el
precio. Los límites duros por instancia (VRAM, latencia máxima por petición) son un
**filtro de factibilidad** antes del LP, no un recurso con μ.

### 2.7 Límites de la derivación

- **$\hat r$ de validación se usó también para elegir hiperparámetros.** Con muchos
  candidatos, el mínimo de $\hat r$ es optimista. En EO el $\hat r$ de prueba quedó a 0.01
  a 0.05 nats del de validación, pero el sesgo de selección y el error estándar de $\hat r$
  son el tema de I4.
- **El costo es medido, no derivado.** La derivación dice cómo entra el costo, no cuánto
  vale. Cuánto vale lo dicen la medición (I1) y el modelo físico (I2).
- **N_inf se supone conocido.** El caso incierto (esperado y robusto) es de I4.

---

## 3. Análisis sobre la envolvente

Resultados formales sobre un conjunto finito de candidatos, con $K = 1$. Las funciones de
`jic/analysis.py` son su implementación, y los tests de `test_analysis.py` los verifican
contra el LP.

### 3.1 El dual del problema discreto es el del LP

**Proposición 1.** Sea $P = \min\{\hat r_i : C_i \le B\}$ y sea LP el relajamiento con
pesos $q$ en el simplex. La función dual del problema discreto,

$$g(\mu) = \min_i\{\hat r_i + \mu\,C_i\} - \mu B,$$

coincide con la del LP, y $\max_{\mu\ge0} g(\mu) = \mathrm{LP} \le P$.

*Prueba.* El dual del LP es $\max_{\mu\ge0,\,\nu}\ \nu - \mu B$ sujeto a
$\nu \le \hat r_i + \mu C_i$ para todo $i$. En el óptimo,
$\nu = \min_i(\hat r_i + \mu C_i)$, que es $g(\mu) + \mu B$. El LP es factible si algún
$C_i \le B$, y entonces hay dualidad fuerte: el valor del LP es $\max_\mu g(\mu)$. La
desigualdad con $P$ es dualidad débil. ∎

En consecuencia, el μ que entrega HiGHS para el LP es también el multiplicador de
Lagrange óptimo del problema de elegir un solo modelo. Minimizar JIC con ese μ es
minimizar el Lagrangiano, y la brecha es $P - \mathrm{LP} \ge 0$.

### 3.2 Rango de μ de cada vértice

Sean $h_1,\dots,h_H$ los vértices de la envolvente convexa inferior, ordenados por costo
creciente (y riesgo decreciente), y $s_j$ las pendientes entre vecinos:

$$s_j = \frac{\hat r_{h_j} - \hat r_{h_{j+1}}}{C_{h_{j+1}} - C_{h_j}},\qquad s_0 = \infty,\quad s_H = 0.$$

Por convexidad, $s_1 > s_2 > \dots > s_{H-1} > 0$.

**Proposición 2.** $h_j$ minimiza $\hat r + \mu C$ si y solo si $s_j \le \mu \le s_{j-1}$.
En el interior del intervalo es el único minimizador; en un extremo empata con el vecino.
Un candidato fuera de la envolvente nunca es el único minimizador.

*Prueba.* $\hat r_{h_j} + \mu C_{h_j} \le \hat r_{h_{j+1}} + \mu C_{h_{j+1}}$ equivale a
$\mu \ge s_j$, y la comparación con $h_{j-1}$ equivale a $\mu \le s_{j-1}$. Por la
convexidad, ganarle a los dos vecinos basta para ganarle a todos los vértices. Un punto
sobre la envolvente o arriba de ella queda, para todo μ, por encima o a la altura de algún
vértice. ∎

Es `mu_ranges`. Los intervalos cubren $[0, \infty)$ sin huecos y solo se tocan en las
pendientes.

### 3.3 μ como función del presupuesto

Sea $V(B)$ el valor del LP. Su epígrafo es la envolvente convexa de los candidatos más el
cuadrante de "más costo y más riesgo", así que $V$ es convexa, no creciente y lineal por
tramos, con quiebres en los costos de los vértices, y vale $\hat r_{h_H}$ desde
$B = C_{h_H}$.

**Proposición 3.** El μ del LP es una subderivada de $-V$:

- con $C_{h_j} < B < C_{h_{j+1}}$, $\mu = s_j$;
- con $B = C_{h_j}$, $\mu \in [s_j, s_{j-1}]$;
- con $B \ge C_{h_H}$, $\mu = 0$ (holgura complementaria).

*Prueba.* Es el análisis de sensibilidad del LP (Boyd y Vandenberghe 2004, sec. 5.6): el
multiplicador óptimo de una restricción $\le B$ cumple $-\mu \in \partial V(B)$. Las
pendientes de $V$ son las $-s_j$. ∎

Las proposiciones 2 y 3 juntas dicen cuánto puede moverse el presupuesto:

- Mientras $B$ esté entre $C_{h_j}$ y $C_{h_{j+1}}$, μ no cambia.
- En cuanto $B$ cruza un vértice, μ salta a la pendiente siguiente.

**Consecuencia: con B entre dos vértices, JIC empata.** Con $\mu = s_j$, los vecinos $h_j$
y $h_{j+1}$ tienen el mismo JIC (proposición 2), y JIC por sí solo no elige entre ellos. El
LP los mezcla. Si se quiere un solo modelo, la información que rompe el empate es el
presupuesto:

- $h_{j+1}$ no cabe;
- $h_j$ cabe, pero el mejor modelo único que cabe puede ser un punto de Pareto que no
  está en la envolvente, y de ahí la brecha.

En EO:

- **smoking con B = 20 J**: cae entre mlp52 (9.4 J) y mlp26 (21.1 J), y el LP da
  μ = 0.00122, la frontera común de sus rangos. El mejor modelo único, mlp51, no es
  vértice; su brecha es 0.0094 nats.
- **IMDb con B = 30 J**: cae entre mlp35 (9.5 J) y mlp37 (34.8 J), con μ = 0.00379. El
  mejor modelo único, mlp13, tiene una brecha de 0.076 nats.

Rangos de μ en el análisis de entrenamiento de EO ($N_{\inf} = 0$, 100 candidatos por
dataset):

| smoking | C (J) | $\hat r$ | μ (nats por ejemplo por J) |
|---|---|---|---|
| log31 | 4.08 | 0.948 | ≥ 0.00336 |
| mlp52 | 9.36 | 0.930 | 0.00122 a 0.00336 |
| mlp26 | 21.1 | 0.916 | 0.00062 a 0.00122 |
| mlp34 | 23.7 | 0.914 | 0.00017 a 0.00062 |
| mlp24 | 38.9 | 0.912 | 0.000169 a 0.00017 |
| mlp45 | 81.8 | 0.904 | 8.1e-6 a 0.000169 |
| mlp0 | 187 | 0.904 | ≤ 8.1e-6 |

| IMDb | C (J) | $\hat r$ | μ (nats por ejemplo por J) |
|---|---|---|---|
| log2 | 5.86 | 1.386 | ≥ 0.226 |
| mlp35 | 9.48 | 0.566 | 0.00379 a 0.226 |
| mlp37 | 34.8 | 0.470 | 0.000193 a 0.00379 |
| mlp16 | 106 | 0.456 | ≤ 0.000193 |

Los rangos estrechos (mlp24 en smoking, apenas $10^{-6}$ de ancho) marcan vértices que
casi están sobre el segmento de sus vecinos. Ganan con un μ muy preciso y en la práctica
empatan con un vecino. Los anchos (mlp35 en IMDb, casi dos órdenes de magnitud) marcan
elecciones robustas al precio.

### 3.4 Ruta de N_inf con presupuesto fijo

Con $B$ fijo y $N_{\inf}$ variable, el candidato $i$ cabe mientras

$$E_i + N_{\inf}\,e_i \le B \iff N_{\inf} \le \tau_i = \frac{B - E_i}{e_i}$$

(con $\tau_i = \infty$ si $e_i = 0$ y $E_i \le B$, y el candidato fuera si $E_i > B$).

**Proposición 4.** El mejor modelo único $i^*(N) = \arg\min\{\hat r_i : \tau_i \ge N\}$ es
constante por tramos y solo cambia en valores de $\tau$. Su riesgo no decrece con
$N_{\inf}$.

*Prueba.* El conjunto factible $\{i : \tau_i \ge N\}$ solo pierde elementos al crecer $N$,
y solo en los $\tau_i$. Un mínimo sobre un conjunto que se achica no baja. ∎

Es `budget_route`, y es exacta: no barre $N_{\inf}$. Contra el barrido de EO
(`ruta_n_inf`, 400 valores de $N_{\inf}$ entre 1 y $10^{10}$) dio 0 discrepancias:

- smoking con B = 300 J: 14 tramos, de mlp0 hasta $1.5\times10^7$ a log19 hasta
  $3.7\times10^8$;
- IMDb con B = 1000 J: 9 tramos, MLPs hasta $4.8\times10^6$ y logísticas después.

### 3.5 Cruces entre dos modelos

**Proposición 5.** Dos candidatos $a$ y $b$ con $e_a \ne e_b$ cuestan lo mismo en

$$N^* = \frac{E_b - E_a}{e_a - e_b},$$

y tienen el mismo JIC, con μ fijo, en

$$N^*_\mu = \frac{(E_b - E_a) + (\hat r_b - \hat r_a)/\mu}{e_a - e_b}.$$

Si el valor no es positivo, uno de los dos es más barato (o mejor) para todo
$N_{\inf} > 0$.

*Prueba.* Igualar $E_a + N e_a = E_b + N e_b$, o
$\hat r_a + \mu(E_a + N e_a) = \hat r_b + \mu(E_b + N e_b)$, y despejar $N$. ∎

Es `n_inf_crossing`. Cuando $\mu\to\infty$, $N^*_\mu \to N^*$: con energía carísima solo
importa el costo. El umbral de I2, $N_{\inf} \approx E_{\text{train}}/e_{\inf} \approx 3\times10^5$
para bert-mini, es el cruce contra un candidato hipotético de entrenamiento gratis y la
misma $e_{\inf}$. Marca dónde la ejecución empieza a pesar más que el entrenamiento.

### 3.6 Invariancia de escala

**Proposición 6.** Al cambiar la unidad de energía por un factor $c$ ($C \to cC$,
$B \to cB$):

- μ y los rangos de μ se dividen entre $c$;
- los JIC, el orden, los pesos del LP, la ruta de $N_{\inf}$, los cruces y el
  hipervolumen en $(\log C, \hat r)$ no cambian;
- el hipervolumen con costo lineal se multiplica por $c$.

Al pasar de nats a bits ($\hat r \to \hat r/\ln 2$), μ se divide entre $\ln 2$ y la elección
no cambia. Al cambiar el tamaño de validación, $\hat r$ por ejemplo no cambia.

*Prueba.* Sustitución directa: $\hat r + (\mu/c)(cC) = \hat r + \mu C$; $\tau_i$ y $N^*$ son
cocientes de energías; $\log(cC) = \log c + \log C$ recorre el eje sin cambiar áreas. ∎

Los tests de `test_scale_invariance.py` y `test_analysis.py` verifican cada punto con J y
mJ.

### 3.7 Varios recursos

Con $K > 1$, las proposiciones 1 y 3 se generalizan tal cual: el dual del LP sigue siendo
el del problema discreto, y $-\mu \in \partial V(B_1,\dots,B_K)$. Lo que cambia es la
geometría:

- **Envolvente.** La envolvente inferior vive en $\mathbb R^{K+1}$, y un candidato gana
  para algún $\mu \in \mathbb R^K_{\ge 0}$ si y solo si está en su cara inferior.
- **Rango de μ.** El rango de cada vértice deja de ser un intervalo y pasa a ser un cono
  poliédrico (su cono normal).
- **Ruta de N_inf.** Con $K = 2$ y $(E, N_{\inf}e)$ como recursos, $N_{\inf}$ solo
  reescala la segunda coordenada.

No está implementado. La librería solo calcula los μ de la forma general (`shadow_prices`).

---

## 4. Qué deja I3

- **La fórmula no cambia.** Se justifica desde dos lados:
  - el Lagrangiano de un presupuesto, que da la forma lineal;
  - MDL precuencial, que explica por qué $\hat r$ va sin término de parámetros y por qué el
    $\log$ de $Kt$ no aplica.
- **La v1 tenía sentido como paso intermedio.** Quitar $\log F$ y $2k$ no fue un ajuste
  empírico: los dos términos venían de problemas distintos al de JIC.
- **JIC empata en los presupuestos intermedios.** Con B entre dos vértices, JIC no decide
  solo; lo que decide es el presupuesto. Conviene reportar siempre el rango de μ del modelo
  elegido y la brecha.
- **Pendiente para I4:**
  - incertidumbre en $\hat r$ (un empate dentro del error estándar es empate);
  - sesgo de selección en validación;
  - $N_{\inf}$ incierto.

## Referencias

- Akaike, H. (1974). A new look at the statistical model identification. *IEEE
  Transactions on Automatic Control*, 19(6).
- Boyd, S. y Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Claeskens, G. y Hjort, N. L. (2003). The focused information criterion. *JASA*, 98(464).
- Dawid, A. P. (1984). Present position and potential developments: some personal views.
  Statistical theory, the prequential approach. *JRSS A*, 147(2).
- Grünwald, P. (2007). *The Minimum Description Length Principle*. MIT Press.
- Levin, L. A. (1973). Universal sequential search problems. *Problems of Information
  Transmission*, 9(3).
- Rissanen, J. (1984). Universal coding, information, prediction, and estimation. *IEEE
  Transactions on Information Theory*, 30(4).
- Schmidhuber, J. (2002). The speed prior: a new simplicity measure yielding near-optimal
  computable predictions. *COLT 2002*.
- Zou, H., Hastie, T. y Tibshirani, R. (2007). On the "degrees of freedom" of the lasso.
  *Annals of Statistics*, 35(5).
