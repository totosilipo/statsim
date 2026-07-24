# Statsim

**Comparador de similitud estadística para fútbol.**

`Statsim` responde una pregunta simple: dado un conjunto de estadísticas de
jugadores, *¿qué tan parecidas son dos entidades
entre sí?*

A diferencia del enfoque más habitual para este problema — la **similitud
del coseno** — `Statsim` usa un método pensado específicamente para datos
deportivos: interpreta cada estadística de forma **relativa a un pool de
referencia** (percentiles) y combina **varias nociones de similitud**
(magnitud, distancia geométrica, forma del patrón, posición discreta en la
distribución) en un único score interpretable de 0 a 100.

```python
import pandas as pd
from statsim import jugadores_similares

df = pd.DataFrame({
    "jugador":        ["Jugador A", "Jugador B", "Jugador C", "Jugador D"],
    "goles_90":       [0.42, 0.51, 0.08, 0.39],
    "asistencias_90": [0.15, 0.22, 0.03, 0.18],
    "regates_90":     [2.1, 1.8, 0.5, 2.4],
})

ranking = jugadores_similares(
    df_pool=df,
    stats=["goles_90", "asistencias_90", "regates_90"],
    columna_id="jugador",
    id_query="Jugador A",
)
print(ranking[["jugador", "similitud"]])
```

## ¿Por qué no similitud del coseno?

La similitud del coseno mide el ángulo entre dos vectores — es decir, si
apuntan en la misma *dirección*, sin importar su magnitud. Esto trae un
problema conocido cuando se aplica a estadísticas deportivas: dos jugadores
con volúmenes de producción muy distintos pueden dar una similitud de coseno
alta si sus *proporciones* entre stats son parecidas, aun cuando en la
práctica nadie los consideraría estadísticamente similares. En el fútbol,
dos jugadores que apuntan en la misma dirección estadística pero con magnitudes
distintas, suele significar que son jugadores distintos.

`Statsim` evita este problema comparando explícitamente las **magnitudes**
(vía z-scores relativos al pool) además de la forma del patrón, y pondera
ambas cosas de forma configurable.

## Instalación

```bash
pip install statsim  # (o clonar el repo e instalar en modo editable)
git clone https://github.com/<totosilipo>/statsim.git
cd statsim
pip install -e .
```

Dependencias: `numpy`, `pandas`, `scipy`. Sin dependencias de frameworks web
ni de ninguna fuente de datos particular, el usuario provee sus propios
DataFrames.

## Cómo funciona (resumen)

1. **`fit()`**: sobre un pool de referencia, calcula percentiles (p10 a p90),
   media y desvío estándar de cada estadística elegida.
2. **Categorización**: cada valor se ubica en una de 7 bandas de percentil,
   de -3 (muy por debajo del pool) a +3 (muy por encima).
3. **Normalización**: cada valor se convierte en un z-score relativo al pool,
   recortado a [-3, 3] para acotar el efecto de outliers.
4. **Métricas de similitud**: se calculan 4 métricas distintas sobre estos
   vectores (error absoluto medio, distancia euclidiana, correlación de
   Pearson, y error absoluto medio sobre las categorías discretas).
5. **Score híbrido**: las 4 métricas se combinan en un promedio ponderado
   (pesos configurables) que da el score final de 0 a 100.

La explicación matemática completa, con el razonamiento detrás de cada
decisión de diseño, está en [`docs/METODOLOGIA.md`](docs/METODOLOGIA.md).

## Advertencia importante: la similitud es relativa al pool

Como todo el cálculo se basa en percentiles y z-scores **del pool con el
que se ajustó el comparador**, el mismo par de jugadores puede dar un
porcentaje de similitud distinto según qué pool se use. Comparar dentro de
"todos los mediocampistas de las 5 grandes ligas" no es lo mismo que
comparar dentro de "todos los jugadores de una liga específica". Esto no es
un error del método, es una propiedad inherente a cualquier comparación
relativa, pero es fundamental tenerlo en cuenta al interpretar resultados
y al elegir qué pool usar para un análisis dado.

## Elección de estadísticas y correlación entre ellas

`statsim` no aplica ningún tratamiento especial (PCA, decorrelación, etc.)
cuando dos estadísticas elegidas están altamente correlacionadas entre sí
(por ejemplo, goles y xG). Esto es intencional: la elección de qué
estadísticas incluir en la comparación queda completamente en manos de
quien usa la librería. Si el objetivo es comparar delanteros específicamente
en su producción ofensiva, es esperable y deseable que varias de esas
estadísticas estén correlacionadas entre sí; tratar de "corregir" esa
correlación diluiría la señal que se está buscando.

## Estado y alcance

Pensado y probado sobre pools de tamaño moderado (aproximadamente 400 jugadores). El cálculo de similitud contra un pool
completo no está vectorizado con numpy puro (usa un loop por entidad), lo
cual es deliberado por legibilidad: para pools de miles de entidades,
vectorizar es una optimización directa pero no incluida por defecto, ver
[`docs/METODOLOGIA.md`](docs/METODOLOGIA.md#posibles-extensiones).

## Licencia

MIT — ver [`LICENSE`](LICENSE).

## Contribuciones

Ver [`CONTRIBUTING.md`](CONTRIBUTING.md).
