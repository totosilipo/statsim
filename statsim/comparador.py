"""
statsim.comparador
==================

Motor de similitud estadística para jugadores de fútbol.
Problema que resuelve
----------------------
La forma más común de comparar dos vectores de estadísticas en la comunidad
de fútbol analytics es la similitud del coseno. El coseno mide únicamente
la *dirección* de los vectores, no su *magnitud*, dos jugadores con perfiles
estadísticos muy distintos en volumen absoluto pueden dar una similitud alta
si sus proporciones relativas entre stats son parecidas, incluso cuando un
scout o analista no los consideraría similares en absoluto.

Este módulo propone un enfoque alternativo, pensado específicamente para
estadísticas deportivas:

1. Las estadísticas se interpretan de forma *relativa a un pool* (percentiles),
   no en términos absolutos — 0.4 goles/90 significa algo distinto para un
   delantero que para un lateral, y algo distinto en una liga que en otra.
2. Se combinan varias nociones de similitud (diferencia de magnitud,
   distancia geométrica, forma del patrón relativo, y posición discreta en
   la distribución) en un único score interpretable de 0 a 100.

Sin dependencias más allá de numpy, pandas y scipy. Sin acoplamiento a
ninguna fuente de datos particular: el usuario provee un DataFrame con las
columnas que quiera comparar.
"""

import warnings

import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.stats import pearsonr, ConstantInputWarning, NearConstantInputWarning
from scipy.spatial.distance import euclidean


# ── Umbrales por percentil ───────────────────────────────────────────────────

@dataclass
class UmbralesPercentil:
    """
    Estadística descriptiva de una columna del pool, calculada una sola vez
    en `ComparadorSimilitud.fit()` y reutilizada en cada comparación.

    Los percentiles p10..p90 definen las 7 bandas usadas por `categorizar_*`.
    mean/std se usan para el z-score de `normalizar_*`.
    """
    p10: float
    p25: float
    p40: float
    p50: float
    p60: float
    p75: float
    p90: float
    min: float
    max: float
    mean: float
    std: float


# ── Comparador principal ─────────────────────────────────────────────────────

class ComparadorSimilitud:
    """
    Comparador de similitud estadística entre entidades (p. ej. jugadores),
    relativo a un pool de referencia.

    Uso típico
    ----------
    >>> comparador = ComparadorSimilitud()
    >>> comparador.fit(df_pool, stats=["goles_90", "xg_90", "pases_clave_90"])
    >>> cat_pool = comparador.categorizar_dataframe(df_pool)
    >>> norm_pool = comparador.normalizar_dataframe(df_pool)
    >>> cat_query = comparador.categorizar_jugador(jugador_dict)
    >>> norm_query = comparador.normalizar_jugador(jugador_dict)
    >>> scores = comparador.hybrid(cat_pool[0], cat_query, norm_pool[0], norm_query)

    Ver `statsim.ranking.calcular_similitud` y `statsim.ranking.armar_ranking`
    para el flujo completo de alto nivel ( comparar un jugador contra un pool
    entero y obtener una tabla ordenada).
    """

    def __init__(self):
        self.umbrales: dict[str, UmbralesPercentil] = {}
        self.stats: list[str] = []
        self.fitted: bool = False

    def fit(self, df_pool: pd.DataFrame, stats: list[str]) -> "ComparadorSimilitud":
        """
        Ajusta el comparador a un pool de referencia.

        Calcula, para cada estadística en `stats`, sus percentiles
        (10/25/40/50/60/75/90), mínimo, máximo, media y desvío estándar.
        Estos valores son la "vara de medir" contra la que se van a
        categorizar y normalizar todas las comparaciones posteriores.

        Importante: el resultado de toda comparación posterior es relativo
        a ESTE pool. El mismo par de entidades puede dar una similitud
        distinta si se ajusta el comparador con un pool diferente (por
        ejemplo, "todos los delanteros de la liga X" vs. "todos los
        delanteros de las 5 grandes ligas"). Esto es una propiedad del
        método, no un defecto: la similitud estadística solo tiene sentido
        en el contexto de un grupo de referencia.

        Parametros
        ----------
        df_pool : pd.DataFrame
            Pool de entidades de referencia. Debe contener las columnas
            listadas en `stats` (columnas faltantes se ignoran silenciosamente).
        stats : list[str]
            Nombres de las columnas/estadísticas a considerar en la comparación.
            El orden de esta lista determina el orden de todos los vectores
            devueltos por el resto de los métodos.

        Returns
        -------
        self, para permitir encadenar: `comparador = ComparadorSimilitud().fit(df, stats)`
        """
        self.stats = list(stats)
        self.umbrales = {}

        for stat in self.stats:
            if stat not in df_pool.columns:
                continue
            col = df_pool[stat].dropna()
            if len(col) == 0:
                continue
            self.umbrales[stat] = UmbralesPercentil(
                p10=float(np.percentile(col, 10)),
                p25=float(np.percentile(col, 25)),
                p40=float(np.percentile(col, 40)),
                p50=float(np.percentile(col, 50)),
                p60=float(np.percentile(col, 60)),
                p75=float(np.percentile(col, 75)),
                p90=float(np.percentile(col, 90)),
                min=float(np.min(col)),
                max=float(np.max(col)),
                mean=float(np.mean(col)),
                std=float(np.std(col)),
            )

        self.fitted = True
        return self

    def _requiere_fit(self):
        if not self.fitted:
            raise RuntimeError(
                "El comparador no fue ajustado todavía. Llamá a .fit(df_pool, stats) "
                "antes de categorizar, normalizar o comparar."
            )

    # ── Categorización en bandas de percentil ────────────────────────────────

    def _categoria(self, valor, stat) -> int:
        """
        Ubica un valor en una de 7 bandas de percentil, devolviendo un
        entero de -3 (banda más baja) a 3 (banda más alta):

            valor <= p10            -> -3
            p10  < valor <= p25     -> -2
            p25  < valor <= p40     -> -1
            p40  < valor <= p60     ->  0   (banda central / "promedio")
            p60  < valor <= p75     ->  1
            p75  < valor <= p90     ->  2
            valor >  p90            ->  3

        Si el valor es NaN, o la estadística no fue ajustada en `fit()`,
        devuelve 0 (categoría neutral) en vez de fallar.
        """
        if pd.isna(valor) or stat not in self.umbrales:
            return 0
        t = self.umbrales[stat]
        if valor <= t.p10:
            return -3
        elif valor <= t.p25:
            return -2
        elif valor <= t.p40:
            return -1
        elif valor <= t.p60:
            return 0
        elif valor <= t.p75:
            return 1
        elif valor <= t.p90:
            return 2
        else:
            return 3

    def categorizar_jugador(self, stats_dict: dict) -> np.ndarray:
        """
        Categoriza una entidad individual (p. ej. un jugador) en bandas de
        percentil, una por estadística, en el mismo orden que `self.stats`.

        Parametros
        ----------
        stats_dict : dict
            Diccionario {nombre_stat: valor} de la entidad a categorizar.
            Stats faltantes en el diccionario se tratan como NaN (categoría 0).

        Returns
        -------
        np.ndarray de forma (n_stats,), valores enteros en [-3, 3].
        """
        self._requiere_fit()
        return np.array([self._categoria(stats_dict.get(s, np.nan), s) for s in self.stats])

    def categorizar_dataframe(self, df_stats: pd.DataFrame) -> np.ndarray:
        """
        Igual que `categorizar_jugador`, pero para todas las filas de un
        DataFrame a la vez.

        Returns
        -------
        np.ndarray de forma (n_filas, n_stats).
        """
        self._requiere_fit()
        result = np.zeros((len(df_stats), len(self.stats)))
        for i, stat in enumerate(self.stats):
            if stat in df_stats.columns:
                result[:, i] = df_stats[stat].apply(lambda x: self._categoria(x, stat))
        return result

    # ── Normalización z-score ─────────────────────────────────────────────────

    def normalizar_jugador(self, stats_dict: dict) -> np.ndarray:
        """
        Normaliza una entidad individual a z-scores relativos al pool,
        recortados (clip) a [-3, 3] para limitar el efecto de outliers
        extremos en las métricas de similitud posteriores.

        z = (valor - media_pool) / desvio_pool

        Stats faltantes, o con desvío estándar 0 en el pool (todos los
        valores del pool son iguales), se normalizan a 0.0 (neutral).

        Returns
        -------
        np.ndarray de forma (n_stats,), valores float en [-3, 3].
        """
        self._requiere_fit()
        out = []
        for stat in self.stats:
            v = stats_dict.get(stat, np.nan)
            if pd.isna(v) or stat not in self.umbrales:
                out.append(0.0)
                continue
            t = self.umbrales[stat]
            if t.std == 0:
                out.append(0.0)
            else:
                out.append(float(np.clip((v - t.mean) / t.std, -3, 3)))
        return np.array(out)

    def normalizar_dataframe(self, df_stats: pd.DataFrame) -> np.ndarray:
        """
        Igual que `normalizar_jugador`, pero vectorizado para todas las
        filas de un DataFrame a la vez.

        Returns
        -------
        np.ndarray de forma (n_filas, n_stats).
        """
        self._requiere_fit()
        result = np.zeros((len(df_stats), len(self.stats)))
        for i, stat in enumerate(self.stats):
            if stat not in df_stats.columns or stat not in self.umbrales:
                continue
            t = self.umbrales[stat]
            if t.std == 0:
                continue
            result[:, i] = np.clip(
                (df_stats[stat].fillna(t.mean) - t.mean) / t.std, -3, 3
            )
        return result

    # ── Métricas individuales de similitud ───────────────────────────────────
    # Todas devuelven un valor en [0, 1]: 1 = idénticos, 0 = máximamente distintos.

    def sim_mae(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Similitud basada en el error absoluto medio (MAE) entre dos vectores
        normalizados (z-scores en [-3, 3]).

        La diferencia absoluta máxima posible por componente es 6 (de -3 a 3),
        por eso se divide por 6: así el resultado queda correctamente
        acotado en [0, 1] incluso en el caso más extremo.

        Es la métrica más "literal": mide directamente cuánto difieren, en
        promedio, los valores normalizados de ambas entidades.
        """
        return 1 - np.mean(np.abs(a - b)) / 6

    def sim_euclidiana(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Similitud basada en la distancia euclidiana entre dos vectores
        normalizados. A diferencia de sim_mae (que promedia diferencias
        componente a componente), la distancia euclidiana penaliza más
        fuerte los vectores con varias diferencias grandes simultáneas
        (por las diferencias al cuadrado).

        Se normaliza dividiendo por la distancia máxima teórica
        sqrt(n_stats * 36), que ocurre cuando cada componente difiere
        en el máximo posible (6, de -3 a 3).
        """
        d = euclidean(a, b)
        return 1 - d / np.sqrt(len(a) * 36)

    def sim_pearson(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Similitud basada en el coeficiente de correlación de Pearson entre
        los dos vectores normalizados.

        A diferencia de sim_mae/sim_euclidiana (que comparan magnitudes),
        Pearson compara el *patrón* relativo: si ambas entidades tienden a
        ser fuertes/débiles en las mismas stats respecto de sí mismas, sin
        importar la magnitud absoluta de esa fortaleza/debilidad.

        El coeficiente de Pearson va de -1 a 1; se reescala a [0, 1] con
        (c + 1) / 2. Si alguno de los vectores es constante (desvío 0, no
        hay correlación definida matemáticamente), se devuelve 0.5 (neutral)
        en vez de fallar.
        """
        if np.std(a) == 0 or np.std(b) == 0:
            return 0.5
        try:
            with warnings.catch_warnings():
                # Vectores casi constantes (std muy chico pero != 0) generan
                # este warning de scipy; el caso ya está contemplado por el
                # chequeo de NaN de abajo, así que se silencia a propósito.
                warnings.simplefilter("ignore", category=(ConstantInputWarning, NearConstantInputWarning))
                c, _ = pearsonr(a, b)
            if np.isnan(c):
                return 0.5
            return (c + 1) / 2
        except Exception:
            return 0.5

    def sim_ordinal(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Similitud basada en el error absoluto medio entre las CATEGORÍAS
        (-3 a 3) de dos entidades, en vez de sus valores normalizados
        continuos.

        Conceptualmente es la misma operación que sim_mae (MAE), pero
        aplicada sobre la representación discretizada en bandas de
        percentil en vez de sobre z-scores continuos. Está correlacionada
        con sim_mae, pero no es idéntica: dos entidades con valores
        continuos muy parecidos pueden caer en bandas de percentil
        distintas si están cerca de un borde (p. ej. p40), y viceversa,
        dos entidades con valores algo distintos pueden caer en la misma
        banda.

        La diferencia absoluta máxima posible entre categorías es 6
        (de -3 a 3), por eso se divide por 6.
        """
        return 1 - np.mean(np.abs(a - b)) / 6

    def hybrid(
        self,
        cat_a: np.ndarray, cat_b: np.ndarray,
        norm_a: np.ndarray, norm_b: np.ndarray,
        pesos: dict[str, float] | None = None,
    ) -> float:
        """
        Combina las 4 métricas individuales en un único score de similitud.

        Pesos por defecto (calibrados empíricamente contra evaluación
        cualitativa experta, priorizando comparación de magnitud/valor
        por sobre forma del patrón):

            40% sim_mae        (diferencia de magnitud, valor a valor)
            25% sim_euclidiana (distancia geométrica global)
            20% sim_pearson    (forma / patrón relativo)
            15% sim_ordinal    (posición discreta en la distribución)

        Parametros
        ----------
        pesos : dict opcional con claves "mae", "euclidiana", "pearson",
            "ordinal" y valores que sumen 1.0, para reemplazar los pesos
            por defecto. Útil para experimentar con distintos balances
            entre "similitud de valor" y "similitud de forma".
        """
        p = pesos or {"mae": 0.40, "euclidiana": 0.25, "pearson": 0.20, "ordinal": 0.15}
        return (
            p["mae"] * self.sim_mae(norm_a, norm_b) +
            p["euclidiana"] * self.sim_euclidiana(norm_a, norm_b) +
            p["pearson"] * self.sim_pearson(norm_a, norm_b) +
            p["ordinal"] * self.sim_ordinal(cat_a, cat_b)
        )
