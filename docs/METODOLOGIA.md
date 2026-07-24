# Metodología

Este documento explica en detalle el método matemático detrás de `statsim`,
el problema que busca resolver, y las decisiones de diseño detrás de cada
paso.

## 1. El problema: comparar estadísticas de fútbol no es comparar vectores genéricos

Comparar dos jugadores por sus estadísticas parece, a primera vista, un
problema de similitud vectorial estándar: cada jugador es un punto en un
espacio de N dimensiones (una por estadística), y "similitud" es alguna
noción de cercanía entre esos puntos.

El enfoque más común que se encuentra en herramientas y artículos de fútbol
analytics para este problema es la **similitud del coseno**:

```
cos(A, B) = (A · B) / (||A|| · ||B||)
```

El coseno mide el ángulo entre dos vectores, y por construcción es
**invariante a escala**: si `B = k · A` para cualquier `k > 0`, entonces
`cos(A, B) = 1` (similitud perfecta), sin importar cuán distinto sea el
volumen absoluto de producción entre A y B.

Esto es un problema real para estadísticas deportivas. Dos delanteros, uno
con 0.2 goles/90 y otro con 0.6 goles/90 (el triple), pero con las mismas
*proporciones relativas* entre goles, asistencias y regates, pueden dar
similitud de coseno cercana a 1.0 — a pesar de que en términos futbolísticos
uno es claramente más productivo que el otro, algo que cualquier analista
consideraría una diferencia relevante.

Un ejemplo de esto podría ser: 

| Jugador | pas/90 | pasesClave/90 | asis/90 |
| --- | ---| --- | --- |
| Mediocampista ofensivo | 92 | 2.3 | 0.4 |
| Mediocampista defensivo| 50 | 1 | 0.2 |

La similitud del coseno considera que proporcionalmente son similares (el segundo es la mitad del primero)
pero sabemos que no es así, pues son dos tipos completamente distintos de jugadores.

`statsim` busca resolver esto comparando explícitamente tanto la **magnitud**
como la **forma** de los vectores de estadísticas, en vez de solo la forma.

## 2. Paso 1: interpretación relativa al pool (percentiles)

Antes de comparar cualquier par de jugadores, `statsim` necesita un **pool de
referencia** — el conjunto de jugadores contra el cual se va a interpretar
cada estadística.

Esto es clave porque una estadística deportiva rara vez tiene sentido en
términos absolutos. "0.4 goles por 90 minutos" es un número excelente para
un lateral y mediocre para un delantero. "10 duelos aéreos ganados" depende
de la posición, del estilo del equipo, de la liga. `statsim` no intenta
resolver esto con normalización por posición automática (eso queda a cargo
de quien arma el pool: filtrar previamente por posición, minutos jugados,
liga, etc.), pero sí asume que **toda estadística debe interpretarse en
relación a un grupo de pares**, no en aislamiento.

`ComparadorSimilitud.fit(df_pool, stats)` calcula, para cada estadística:

- Percentiles 10, 25, 40, 50, 60, 75, 90
- Mínimo, máximo, media, desvío estándar

Estos valores son la base de los dos pasos siguientes.

## 3. Paso 2: dos representaciones en paralelo

`statsim` transforma cada estadística de dos formas distintas y las usa
en paralelo durante el resto del cálculo.

### 3.1. Categorización en bandas de percentil

Cada valor se ubica en una de 7 bandas:

| Condición                | Categoría |
|---------------------------|:---------:|
| valor ≤ p10                | -3        |
| p10 < valor ≤ p25          | -2        |
| p25 < valor ≤ p40          | -1        |
| p40 < valor ≤ p60          |  0        |
| p60 < valor ≤ p75          |  1        |
| p75 < valor ≤ p90          |  2        |
| valor > p90                |  3        |

Las bandas no cubren el mismo ancho de percentil (10, 15, 15, 20, 15, 15, 10
puntos porcentuales respectivamente) — esto es deliberado: le da más
resolución a las colas de la distribución, donde suelen estar los perfiles
más diferenciados, y menos a la zona central, donde hay más densidad de
jugadores "de perfil promedio".

Esta representación discretizada es útil porque es **robusta a la forma
exacta de la distribución** (no asume normalidad) y da una interpretación
directa: "está en el 10% más bajo/alto del pool en esta estadística".

### 3.2. Normalización z-score

Cada valor se convierte en:

```
z = (valor - media_pool) / desvio_pool
```

recortado (`clip`) al rango [-3, 3] para acotar el efecto de outliers
extremos (un solo jugador con un valor desproporcionado en una estadística
no debería dominar el cálculo de distancia).

A diferencia de la categorización, esta representación **preserva magnitud
continua**: dos jugadores en la misma banda de percentil pueden tener
z-scores distintos, y esa diferencia fina sigue siendo relevante para el
cálculo de similitud final.

## 4. Paso 3: cuatro métricas de similitud, cuatro nociones distintas

Sobre estas dos representaciones (categorías y z-scores) se calculan cuatro
métricas, todas normalizadas al rango [0, 1] (1 = idénticos, 0 = máxima
diferencia posible).

### 4.1. `sim_mae` — error absoluto medio (sobre z-scores)

```
sim_mae(a, b) = 1 - mean(|a - b|) / 6
```

La diferencia máxima posible por componente entre dos z-scores en [-3, 3]
es 6. Dividir por 6 garantiza que el resultado está correctamente acotado
en [0, 1] en cualquier caso, incluyendo el extremo (dos vectores en
extremos opuestos en todas las dimensiones).

Es la métrica más directa: compara, componente a componente, cuánto
difieren los valores normalizados.

### 4.2. `sim_euclidiana` — distancia euclidiana (sobre z-scores)

```
d(a, b) = sqrt(sum((a_i - b_i)^2))
sim_euclidiana(a, b) = 1 - d(a, b) / sqrt(n_stats * 36)
```

La distancia euclidiana, a diferencia del MAE, penaliza más fuerte los
vectores con varias diferencias grandes simultáneas (por el término
cuadrático). El denominador `sqrt(n_stats * 36)` es la distancia máxima
teórica posible dado el clipping a [-3, 3] (cada componente puede diferir
como máximo en 6, y hay `n_stats` componentes).

### 4.3. `sim_pearson` — correlación de Pearson (sobre z-scores)

```
c = pearsonr(a, b)
sim_pearson(a, b) = (c + 1) / 2
```

Mide si ambos vectores tienen el mismo **patrón relativo** — si tienden a
ser fuertes/débiles en las mismas dimensiones, independientemente de la
magnitud absoluta. El coeficiente de Pearson va de -1 a 1; se reescala a
[0, 1]. Si alguno de los vectores es constante (desvío estándar 0), Pearson
no está matemáticamente definido, y se usa 0.5 (neutral) como fallback.

Esta es la única de las cuatro métricas que "perdona" diferencias de
magnitud si el patrón relativo es el mismo — es, en cierto sentido, la
métrica más parecida en espíritu a la similitud del coseno tradicional,
pero usada aquí como *una de cuatro señales*, no como la única.

### 4.4. `sim_ordinal` — error absoluto medio (sobre categorías)

```
sim_ordinal(a, b) = 1 - mean(|a - b|) / 6
```

Misma fórmula que `sim_mae`, pero aplicada a las categorías discretas
(-3 a 3) en vez de a los z-scores continuos.

**Nota sobre redundancia parcial con `sim_mae`**: ambas métricas calculan
la misma operación (MAE) sobre representaciones derivadas de los mismos
datos, por lo que están correlacionadas entre sí — no son dos señales
independientes. La diferencia práctica aparece en los bordes de percentil:
dos valores muy cercanos entre sí pero a ambos lados de un corte de
percentil (p. ej. justo debajo y justo encima de p60) caen en categorías
distintas y por lo tanto `sim_ordinal` los penaliza más de lo que lo haría
`sim_mae` sobre sus z-scores (que sí "ve" que están cerca en magnitud
real). `sim_ordinal` se mantiene en el score híbrido porque aporta esta
sensibilidad adicional a la posición discreta en la distribución, aunque
con un peso deliberadamente bajo (15%) dado que gran parte de su
información ya está capturada por `sim_mae`.

## 5. Paso 4: score híbrido

```
hybrid = 0.40 · sim_mae + 0.25 · sim_euclidiana + 0.20 · sim_pearson + 0.15 · sim_ordinal
```

Los pesos por defecto priorizan deliberadamente las métricas basadas en
**magnitud/valor** (`sim_mae` + `sim_euclidiana` = 65%) por sobre las
basadas en **forma del patrón** (`sim_pearson` + `sim_ordinal` = 35%). Esta
elección es la respuesta directa al problema descrito en la sección 1: si
el coseno (una métrica pura de forma) sobrestima similitud entre jugadores
de magnitud muy distinta, la corrección natural es que la magnitud pese
más que la forma en el score final.

Estos pesos fueron calibrados de forma iterativa, comparando el score
resultante contra evaluación cualitativa de jugadores conocidos por
quienes desarrollamos la librería (no mediante un benchmark formal contra
un panel de expertos o una función de pérdida optimizada). Son un punto de
partida razonable, no una verdad matemática única — por eso `hybrid()`
acepta un diccionario `pesos` opcional para quien quiera experimentar con
otro balance según su caso de uso.

El resultado final se multiplica por 100 y se redondea a 1 decimal, para
presentarse como un porcentaje de 0 a 100.

## 6. Limitaciones conocidas y decisiones de diseño explícitas

Estas son limitaciones reales del método, documentadas para que quien use la librería sepa exactamente qué
asume el modelo:

- **Dependencia del pool**: todo resultado es relativo al pool con el que
  se ajustó el comparador. No existe una noción de "similitud absoluta"
  fuera de un pool de referencia. Ver README.md.

- **Correlación entre estadísticas no tratada**: si dos estadísticas
  elegidas están altamente correlacionadas (p. ej. goles y xG), ambas
  "cuentan" en el cálculo de distancia sin ajuste. Esto es intencional:
  la selección de qué estadísticas incluir queda en manos de quien usa la
  librería, y en muchos casos (comparar jugadores de la misma posición en
  sus estadísticas características) esa correlación es información
  deseada, no ruido a corregir.

- **Pesos calibrados empíricamente, no optimizados formalmente**: como se
  detalla en la sección 5.

- **Sin ponderación por relevancia de estadística individual**: todas las
  estadísticas en la lista `stats` pesan igual dentro de cada métrica. Si
  se desea que ciertas estadísticas influyan más que otras en el resultado
  final, ese ajuste debe hacerse *antes* de pasar los datos a `statsim`
  (por ejemplo, duplicando o escalando columnas relevantes en el pool).

## Posibles extensiones

Ideas para quien quiera contribuir o extender la librería (ver
`CONTRIBUTING.md`):

- **Vectorización del calculo final**: `calcular_similitud` itera con un loop
  Python por entidad del pool. Para pools de miles de entidades, esto se
  puede reemplazar por operaciones matriciales con broadcasting (restar el
  vector de consulta a toda la matriz del pool de una sola vez). Para
  pools de tamaño típico en scouting (decenas a un par de cientos de
  jugadores, luego de filtrar por posición/minutos/liga), la diferencia de
  rendimiento es despreciable.
- **Ponderación por estadística individual** dentro del propio comparador,
  en vez de requerir que el usuario preprocese los datos.
- **Validación formal de los pesos del híbrido** contra un benchmark de
  similitud y varios tests hasta obtener en la mayoría de casos el resultado deseado.
- **Manejo opcional de correlación** (p. ej. PCA) como alternativa
  configurable, para quien prefiera ese enfoque en vez del actual. Esto sería útil en caso
  de querer trabajar con datos muy generales y jugadores muy variados.
