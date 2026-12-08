# I4. La decisión de JIC con barras de error

Iteración 4 de la investigación sobre JIC (2026-12-08). Librería en `jic/uncertainty.py`
(tests en `jic/tests/test_uncertainty.py`); datos regenerados en Pixilate con
`pixilate/i4_eo.py` sobre el código del proyecto de EO, resumen con
`pixilate/i4_resumen.py`, resultados en `pixilate/resultados/i4/`.

## Preguntas

1. **r̂ es una estimación** (punto 6). Cuando dos candidatos difieren en r̂ por menos de su
   error, ¿JIC elige o empata? ¿Qué tan estable es la elección del LP si se repite con otra
   muestra de validación y otra medición de energía?
2. **N_inf no se conoce** (punto 4). ¿Qué cambia si las predicciones futuras son una
   distribución en vez de un número? ¿Cuánto cuesta decidir antes de saberlo?
3. **La búsqueda es aleatoria** (punto 9). En EO, TPE terminó con más hipervolumen que
   NSGA-II con una sola semilla. ¿Se sostiene con cinco?

Criterios de aceptación de `steps.md`: un empate dentro del error estándar se reporta como
empate; las reglas robusta y esperada coinciden cuando N_inf es determinista.

## Fuentes de incertidumbre

| Fuente | Qué mueve | Cómo se estima aquí |
|---|---|---|
| Muestra de validación | r̂ | deviance por ejemplo; error pareado entre modelos |
| Semilla y no determinismo de la GPU | r̂ | reentrenar (prueba de EO, reentreno de I4) |
| Medición de energía | C | CV de repetir la medición en EO (2 a 12 %) |
| Predicciones futuras | C, a través de N_inf | distribución de N_inf, tres reglas |
| Búsqueda | qué candidatos existen | varias semillas del muestreador |

Las tres primeras son las de cualquier comparación de modelos; la cuarta es propia de un
criterio con costo de ciclo de vida. μ no aparece en la tabla porque no es una fuente:
hereda la incertidumbre de r̂ y C a través del LP.

## 1. Empates en r̂ y la regla de un error estándar

### 1.1 Diferencia pareada

r̂_i es la media de las deviances por ejemplo d_{ji} en n ejemplos de validación. Todos los
candidatos se evalúan en los mismos ejemplos, así que la diferencia contra el ganador w se
estima con las diferencias por ejemplo:

```
Δ_i  = (r̂_i − r̂_w) + μ·(C_i − C_w)
EE²  = Var_j(d_{ji} − d_{jw}) / n  +  μ²·(EE(C_i)² + EE(C_w)²)
```

El primer término es el error pareado de la diferencia de riesgos. Es mucho menor que el
de cada r̂ por separado porque los ejemplos difíciles lo son para todos los modelos: en
smoking el EE de un r̂ es ~0.011 nats y el de la diferencia entre dos MLP vecinos, 0.002
a 0.004. El segundo término supone que la medición de energía es independiente entre
modelos y de los ejemplos, que es como se mide (ventanas separadas). Con μ = 0 la energía
no entra.

Un candidato **empata** con el ganador si Δ_i ≤ z·EE, con z = 1 por defecto
(`jic_ties`). La regla de un error estándar (Breiman, Friedman, Olshen y Stone 1984;
Hastie, Tibshirani y Friedman 2009, sección 7.10) elige, entre los que empatan, el más
simple; aquí, el más barato (`cheapest_tied`). Es la forma explícita de la preferencia de
diseño del proyecto: cuando la diferencia en riesgo no se distingue del ruido, decide la
energía.

Δ_i y EE son invariantes de escala: pasar de J a mJ multiplica C y EE(C) por 1000 y
divide μ entre 1000 (hay test).

### 1.2 Resultados en EO

Para esto hacían falta las deviances por ejemplo, que EO no guardó. `i4_eo.py` reentrenó
los 200 trials con sus hiperparámetros y su semilla, sin medir energía (se usa la de EO).
Smoking y el MLP de IMDb reproducen r̂ hasta 1e-16; la logística de IMDb hasta 1e-4. Los
transformers no son reproducibles con la misma semilla: |Δr̂| mediano 0.006 nats, máximo
0.026, y un trial (distilbert, lr 3.8e-4) divergió (0.63 → 1.39). Para ellos se usan las
deviances del reentreno, no el r̂ de EO.

**Smoking con μ = 0 (solo riesgo).** mlp0 (187 J) gana; mlp45 (82 J) queda a 0.0009 nats
con EE 0.0025: empate. La regla de un EE elige mlp45, con 2.3 veces menos energía. El
siguiente (mlp41) ya no empata.

**Smoking con el μ del LP (B = 20 J, μ = 0.00122).** Empatan cinco: mlp26 (21.1 J),
mlp52 (9.4 J), mlp53, mlp34 y mlp27. mlp26 y mlp52 empatan exactamente (Δ = 1e-15): es el
hallazgo de I3, con B entre dos vértices el μ del LP hace empatar a los vecinos. La regla
de un EE rompe ese empate hacia el más barato, mlp52, que también es el vértice que cabe en
B. El modelo único de EO, mlp51 (17.7 J), queda a 0.0066 con EE 0.0042: no empata con el
ganador de JIC, porque elegir el de menor r̂ que cabe no es lo mismo que minimizar JIC.

**IMDb con μ = 0.** Gana mlp16 (MLP sobre TF-IDF, 106 J, r̂ 0.456). Tres distilbert
empatan con él: 0.459, 0.460 y 0.466, con EE de 0.015. La regla de un EE elige mlp16:
130 veces menos energía que cualquiera de ellos. EO había dicho que "distilbert empata en
r̂ de validación con el mejor MLP"; ahora es un enunciado con error estándar. En prueba
distilbert sí ganó (0.439 contra 0.467): la validación de 5,000 ejemplos no alcanzaba a
separarlos.

**IMDb con el μ del LP (B = 30 J, μ = 0.00379).** mlp35 (9.5 J) y mlp37 (34.8 J)
empatan exactamente (vecinos en la envolvente, como en smoking); mlp13 también empata, pero
por su energía: una de sus tres repeticiones en EO midió 50.7 J contra ~14 J de las
otras, y ese valor atípico infla su CV y su EE. La regla de un EE elige mlp35. Un solo
atípico basta para abrir un empate: el CV de energía conviene estimarlo con una medida
robusta (mediana de desviaciones absolutas) o con más repeticiones.

### 1.3 Semilla contra muestra de validación

El EE pareado solo ve la muestra de validación. Una búsqueda entrena cada candidato con una
sola semilla, así que su r̂ también trae el ruido del entrenamiento. `i4_eo.py semillas`
reentrenó con 10 semillas (0 a 9), en validación, los 15 modelos que empatan o deciden en
las secciones 1.2 y 2. En los transformers la cabeza de clasificación se inicializa siempre
con la semilla 0, así que ahí la semilla solo mueve el orden de los lotes y el dropout.

| Modelos | DE de r̂ entre 10 semillas | EE pareado contra el ganador |
|---|---|---|
| smoking, 8 MLP | 0.0013 a 0.0027 | 0.0025 a 0.0034 |
| IMDb, mlp16 y mlp37 | 0.0026 y 0.0045 | 0.0041 |
| IMDb, mlp13 y mlp35 | 0.0073 y 0.0064 | 0.009 a 0.010 |
| IMDb, distilbert 16, 17 y 19 | 0.0046 a 0.0066 | 0.015 |

La variación por semilla es del mismo orden que el EE pareado: en los MLP de smoking va
de 0.4 a 1.1 veces el pareado. Contando las dos semillas (la del candidato y la del
ganador), el error de la diferencia es

```
EE_total² = Var_j(d_{ji} − d_{jw}) / n + DE_semilla,i² + DE_semilla,w²
```

y sube entre 1.1 y 1.7 veces sobre el pareado. Con μ = 0 **ningún empate cambia** en los
dos datasets: los que empataban siguen empatando (mlp45 con mlp0; los tres distilbert con
mlp16) y los que no, tampoco (el más cercano, mlp37 contra mlp16, queda a 0.0138 con
EE_total 0.0066). La semilla ensancha el intervalo, pero en estos datos no mueve la
decisión. En prueba, con tres semillas, la DE había salido de 0.001 a 0.013 (EO): mismo
orden.

Para usar `jic_ties` con semilla, el EE de la semilla se suma como un término más. La
función acepta `cost_se` y no un término de semilla; con DE de semilla conocidas, la
corrección se hace sobre `Tie.se` como arriba (`i4_resumen.semillas`). No se agrega a la
librería mientras no haya un segundo uso.

## 2. Bootstrap de la decisión completa

`bootstrap_selection` remuestrea los ejemplos de validación (las mismas filas para todos
los modelos), multiplica cada costo por ruido lognormal con su CV medido, y resuelve el LP
en cada remuestra. 1,000 remuestras por dataset.

| | Smoking, B = 20 J | IMDb, B = 30 J |
|---|---|---|
| μ puntual | 0.00122 | 0.00379 |
| μ, intervalo de 90 % | [0.00012, 0.00166] | [0.00288, 0.00427] |
| Modelo único de EO | mlp51 | mlp13 |
| Frecuencia con que gana | mlp26 30 %, mlp51 24 %, mlp53 16 %, mlp27 10 %, otros 20 % | mlp13 61 %, mlp35 39 % |
| Frecuencia en la envolvente | mlp52 85 %, mlp34 52 %, mlp26 52 %, mlp29 34 % | mlp16 y mlp37 100 %, log2 64 %, mlp35 62 % |

Tres lecturas:

- **El modelo único es inestable; la envolvente no tanto.** En smoking, el modelo único
  que elegía EO (mlp51) gana en una de cada cuatro remuestras y casi nunca está en la
  envolvente (0.3 %). Elegir "el de menor r̂ que cabe en B" amplifica el ruido, porque
  cerca del presupuesto hay muchos candidatos casi iguales. La envolvente y la regla de un
  EE sobre JIC son más estables.
- **μ tiene un intervalo ancho cuando la frontera es plana.** En smoking el intervalo de
  90 % cubre un orden de magnitud: con varios candidatos cerca de B, la pendiente de la
  envolvente cambia de vecino a vecino entre remuestras. En IMDb, con la frontera más
  curva, μ se mueve ±25 %.
- **En IMDb la elección es un empate de dos.** mlp13 y mlp35 se reparten las victorias,
  igual que en la tabla de empates.

## 3. N_inf incierto

### 3.1 Tres reglas que son una

Con N_inf aleatorio, C_i(N) = E_train,i + N·e_inf,i también lo es. Para una mezcla w del
LP, C_w(N) = Σ wᵢ E_train,i + N·Σ wᵢ e_inf,i, que es lineal y no decreciente en N porque
e_inf ≥ 0. De ahí:

**Proposición 1 (costo esperado).** Con μ fijo, E[JIC_i] = r̂_i + μ·C_i(E[N]). El
presupuesto sobre el costo esperado, E[C_w] ≤ B, es el LP evaluado en E[N].

**Proposición 2 (restricción probabilística).** P(C_w(N) ≤ B) ≥ 1 − α equivale a
C_w(q_{1−α}) ≤ B, con q_{1−α} el cuantil 1 − α de N. *Prueba:* si Σ wᵢ e_inf,i = 0 no
depende de N. Si es positivo, C_w(N) ≤ B ⇔ N ≤ N_w := (B − Σ wᵢ E_train,i)/Σ wᵢ e_inf,i,
así que la restricción es F_N(N_w) ≥ 1 − α ⇔ N_w ≥ q_{1−α} ⇔ C_w(q_{1−α}) ≤ B (con q el
cuantil inferior, F_N(N_w) ≥ 1 − α ⇔ N_w ≥ q_{1−α}). ∎ El LP con restricción
probabilística es el LP determinista en q_{1−α}: sigue siendo un LP, con su μ y su brecha.

**Proposición 3 (robusta).** C_w(N) ≤ B para todo N del soporte equivale a C_w(N_max) ≤ B.
Es el caso α = 0. Si el soporte no está acotado, ningún candidato con e_inf > 0 es
robustamente factible.

**Corolario.** Si N es determinista, E[N] = q_{1−α} = N_max y las tres reglas coinciden
(criterio de aceptación; hay test).

**Proposición 4 (monotonía).** El conjunto factible {i : C_i(N_eff) ≤ B} se encoge al
crecer N_eff, así que el r̂ del modelo único elegido no baja. Una regla más cautelosa
(N_eff mayor) nunca elige un modelo con menor riesgo. Ojo: E[N] ≤ q_{1−α} no está
garantizado en general (una cola muy pesada puede poner la media arriba del cuantil 95);
con lognormal de σ hasta un orden de magnitud sí se cumple.

**Valor de la información perfecta.** Si N se conociera antes de elegir, se tomaría el
mejor modelo que cabe en cada N. `perfect_information` da E_N[r̂*(N)], y r̂(regla) − E_N[r̂*(N)]
es lo que se paga por decidir antes. Es ≥ 0 para cualquier regla que nunca viole B.

### 3.2 Resultados en smoking, B = 300 J

N_inf lognormal con mediana 1e6, 1e7 o 1e8 y σ de 0, 0.5 o 1 órdenes de magnitud
(20,000 muestras). Extracto de `n_inf-smoking.csv`:

| Mediana | σ | Regla | N efectivo | Elige | r̂ | P(viola B) |
|---|---|---|---|---|---|---|
| 1e7 | 0 | las tres | 1e7 | mlp0 | 0.9035 | 0 |
| 1e7 | 0.5 | esperado | 1.9e7 | mlp45 | 0.9044 | 6.6 % |
| 1e7 | 0.5 | probabilístico (α = 5 %) | 6.6e7 | mlp5 | 0.9105 | 4.7 % |
| 1e7 | 0.5 | robusto | 1.2e9 | ninguno cabe | | |
| 1e6 | 1 | esperado | 1.4e7 | mlp0 | 0.9035 | 11.7 % |
| 1e6 | 1 | probabilístico | 4.2e7 | mlp45 | 0.9044 | 4.0 % |
| 1e8 | 0.5 | esperado | 2.0e8 | log1 | 0.9275 | 22.6 % |
| 1e8 | 0.5 | probabilístico | 6.9e8 | ninguno cabe | | |

Con información perfecta, r̂ esperado de 0.9046 (mediana 1e7, σ = 0.5) y 0.9167 (1e8,
σ = 0.5, donde en 13 % de los escenarios nada cabe).

- **La regla esperada viola el presupuesto seguido:** 7 a 23 % de las veces en estos
  casos. Es lo que pasa al tratar el costo de ciclo de vida como si fuera su media.
- **La robusta con soporte no acotado no sirve:** con 20,000 muestras de una lognormal, el
  máximo es enorme y nada cabe. La regla robusta pide declarar un N_max finito (un tope de
  contrato, de capacidad o de vida útil); sin él, la regla útil es la probabilística.
- **El precio de la cautela es chico cuando la frontera es plana.** Con mediana 1e7 y
  σ = 0.5, pasar de esperado a probabilístico cuesta 0.006 nats, del orden del EE pareado
  de la sección 1: la protección contra el exceso de presupuesto sale casi gratis.

## 4. TPE contra NSGA-II con cinco semillas

Las búsquedas de EO de los MLP (smoking 60 trials, IMDb 40), con las semillas 1 a 4 del
muestreador además de la 0 original. La semilla de entrenamiento se queda en 0 y el
espacio de búsqueda no cambia. Para el hipervolumen, en (log10 E_train, r̂), la referencia
es el peor E_train y el peor r̂ de las diez búsquedas de cada dataset.

**Un cuidado de medición.** Las búsquedas originales de smoking (semilla 0) se midieron con
P_idle de 26 W (TPE) y 20 W (NSGA-II), con una sesión de Windows abierta en Pixilate. Las
semillas 1 a 4 se midieron a 13-15 W. La energía total no es comparable entre sesiones
(EO, I1), así que en smoking la comparación limpia es con las semillas 1 a 4. En IMDb todas
las sesiones midieron 10.7 a 11.8 W.

| | TPE | NSGA-II | Welch (p) | TPE gana |
|---|---|---|---|---|
| smoking, 5 semillas | 0.796 ± 0.019 | 0.693 ± 0.071 | 0.03 | 5 de 5 |
| smoking, semillas 1 a 4 | 0.802 ± 0.017 | 0.683 ± 0.077 | 0.05 | 4 de 4 |
| IMDb, 5 semillas | 3.39 ± 0.11 | 3.17 ± 0.24 | 0.11 | 4 de 5 |

(media ± DE; "TPE gana" compara semilla con semilla, que no es un pareo real porque la
semilla significa cosas distintas en cada muestreador, pero da el conteo).

- **En smoking el resultado de EO se sostiene:** TPE tiene más hipervolumen con cualquier
  semilla. En IMDb va en la misma dirección sin ser concluyente con cinco semillas.
- **La diferencia mayor está en la dispersión:** NSGA-II tiene de 2 a 4 veces la DE de TPE.
  Con población 10 y 40 a 60 trials son 4 a 6 generaciones, y a veces no llega a los modelos
  baratos: su E_train mínimo va de 5.5 a 15.7 J en smoking, contra 4.9 a 5.9 J con TPE. El
  hipervolumen en log E premia justo ese extremo barato.
- **Para JIC importa la parte barata de la frontera**, que es donde cae el presupuesto
  cuando μ es grande. Con presupuestos de decenas de trials, TPE es la opción por defecto.
  No se probó NSGA-II con más trials ni con otra población.

## 5. Supuestos de uso (punto 14)

Lo que JIC supone de quien lo usa, con la parte formal que lo respalda:

1. **r̂ de validación con su deviance por ejemplo.** Guardar las deviances por ejemplo, no
   solo la media: sin ellas no hay error pareado ni bootstrap (EO tuvo que reentrenar 200
   trials para recuperarlas). `aic_risk` queda como chequeo, no como sustituto (EO).
2. **Empates explícitos.** Reportar el conjunto de empate con z = 1 y elegir con la regla
   de un error estándar. Con μ del LP y B entre vértices, los dos vecinos empatan
   exactamente (I3, sección 3.2); la regla elige el más barato, que es el que cabe.
3. **Semilla.** Su DE es del orden del EE pareado (sección 1.3): sumarla al EE de la
   diferencia, estimada con unas cuantas semillas de los modelos cercanos al ganador, no de
   todos. En EO no cambió ningún empate. Ni la misma semilla reproduce el r̂ de un
   transformer en GPU (sección 1.2).
4. **Energía con repeticiones y en una sola sesión.** El CV medido entra al EE de Δ y al
   bootstrap. Las comparaciones valen dentro de una sesión de medición (EO, I1).
5. **N_inf como distribución y una regla declarada.** Esperado si el presupuesto es
   blando (se puede exceder y compensar); probabilístico con α declarado si es duro;
   robusto solo con un N_max acotado. Las tres son el mismo LP en un N efectivo
   (proposiciones 1 a 3), así que `budget_route`, `mu_ranges` y los cruces de I3 siguen
   valiendo con N_eff en lugar de N.
6. **Reportar μ con intervalo.** μ hereda el ruido de r̂ y C y puede variar un orden de
   magnitud cuando la frontera es plana cerca de B.
7. **Búsqueda.** TPE por defecto con decenas de trials (sección 4); comparar búsquedas solo
   con energía medida en una misma sesión.
8. **Fuera de alcance:** reentrenamiento periódico (punto 5: C = R·E_train + e_inf·Σ N_t,
   con costo de cambio), y una distribución conjunta de N_inf y del riesgo futuro (deriva
   de datos).

## Reproducir

```powershell
# En Pixilate, desde Desktop\Personal\EO-Proyecto con i4_eo.py copiado ahí
.venv\Scripts\python.exe -W ignore i4_eo.py todo       # ~25 min de deviances + ~2 h de búsquedas
.venv\Scripts\python.exe -W ignore i4_eo.py semillas   # ~1 h, casi todo en distilbert
```

```bash
# En Aerilate, con resultados-i4/ copiado a pixilate/resultados/i4/ (sin optuna.db)
python pixilate/i4_resumen.py
```

## Referencias

- Breiman, L., Friedman, J., Olshen, R. y Stone, C. (1984). *Classification and
  Regression Trees*. Wadsworth. (Regla de un error estándar.)
- Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The Elements of Statistical
  Learning*, 2.ª ed. Springer, sección 7.10.
- Charnes, A. y Cooper, W. W. (1959). Chance-constrained programming. *Management
  Science* 6(1), 73-79. (Restricciones probabilísticas.)
- Ben-Tal, A., El Ghaoui, L. y Nemirovski, A. (2009). *Robust Optimization*. Princeton
  University Press.

Referencias escritas de memoria: verificar en Scholar antes de citarlas.
