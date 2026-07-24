"""
statsim.ranking
==============

Funciones de alto nivel: comparar una entidad de consulta contra un pool
entero y obtener una tabla de resultados ordenada por similitud.

Estas funciones son la forma recomendada de usar la librería para el caso
de uso típico ("¿qué jugadores del pool se parecen más a este jugador?").
Para casos más específicos (comparar solo dos entidades puntuales, cambiar
pesos, etc.) se puede usar `ComparadorSimilitud` directamente.
"""

import numpy as np
import pandas as pd

from .comparador import ComparadorSimilitud


def calcular_similitud(
    comparador: ComparadorSimilitud,
    cat_pool: np.ndarray, cat_query: np.ndarray,
    norm_pool: np.ndarray, norm_query: np.ndarray,
    pesos: dict | None = None,
) -> dict[str, np.ndarray]:
    """
    Calcula las 4 métricas individuales y el score híbrido, para cada fila
    del pool contra una única entidad de consulta.

    Parameteros
    ----------
    comparador : ComparadorSimilitud ya ajustado con `.fit()`.
    cat_pool, norm_pool : matrices (n_filas, n_stats) devueltas por
        `comparador.categorizar_dataframe` / `normalizar_dataframe`.
    cat_query, norm_query : vectores (n_stats,) devueltos por
        `comparador.categorizar_jugador` / `normalizar_jugador` para la
        entidad de consulta.
    pesos : ver `ComparadorSimilitud.hybrid`.

    Returns
    -------
    dict con arrays numpy de forma (n_filas,), uno por métrica:
        {"mae": ..., "euclidiana": ..., "pearson": ..., "ordinal": ..., "hybrid": ...}
    """
    n = cat_pool.shape[0]
    mae = np.zeros(n)
    euc = np.zeros(n)
    pea = np.zeros(n)
    ordi = np.zeros(n)
    hyb = np.zeros(n)

    for i in range(n):
        mae[i] = comparador.sim_mae(norm_pool[i], norm_query)
        euc[i] = comparador.sim_euclidiana(norm_pool[i], norm_query)
        pea[i] = comparador.sim_pearson(norm_pool[i], norm_query)
        ordi[i] = comparador.sim_ordinal(cat_pool[i], cat_query)
        hyb[i] = comparador.hybrid(cat_pool[i], cat_query, norm_pool[i], norm_query, pesos=pesos)

    return {"mae": mae, "euclidiana": euc, "pearson": pea, "ordinal": ordi, "hybrid": hyb}


def armar_ranking(
    df_pool: pd.DataFrame,
    scores: dict[str, np.ndarray],
    columna_id: str,
    id_query: str | None = None,
) -> pd.DataFrame:
    """
    Construye el DataFrame de ranking final, listo para mostrar, a partir
    del pool original y los scores calculados por `calcular_similitud`.

    Parametros
    ----------
    df_pool : DataFrame original del pool (mismo orden de filas que se usó
        para calcular `scores`).
    scores : dict devuelto por `calcular_similitud`.
    columna_id : nombre de la columna del pool que identifica a cada
        entidad (p. ej. "jugador", "nombre", "id").
    id_query : si se pasa, excluye del ranking la fila cuyo valor en
        `columna_id` coincide (case-insensitive) con este valor. Útil para
        no listar a la propia entidad de consulta como "similar a sí misma"
        cuando la consulta también pertenece al pool.

    Returns
    -------
    pd.DataFrame ordenado de mayor a menor similitud híbrida, con columnas
    adicionales: sim_mae, sim_euclidiana, sim_pearson, sim_ordinal, similitud
    (todas como porcentaje 0-100, redondeado a 1 decimal).
    """
    result = df_pool.copy()
    result["sim_mae"] = (scores["mae"] * 100).round(1)
    result["sim_euclidiana"] = (scores["euclidiana"] * 100).round(1)
    result["sim_pearson"] = (scores["pearson"] * 100).round(1)
    result["sim_ordinal"] = (scores["ordinal"] * 100).round(1)
    result["similitud"] = (scores["hybrid"] * 100).round(1)

    if id_query is not None:
        result = result[result[columna_id].astype(str).str.lower() != id_query.lower()]

    return result.sort_values("similitud", ascending=False).reset_index(drop=True)


def jugadores_similares(
    df_pool: pd.DataFrame,
    stats: list[str],
    columna_id: str,
    id_query: str,
    pesos: dict | None = None,
) -> pd.DataFrame:
    """
    Atajo de conveniencia para el caso de uso más común: dado un pool que
    incluye a la entidad de consulta, ajustar el comparador, categorizar y
    normalizar todo, y devolver directamente el ranking de más a menos
    similar (excluyendo a la propia entidad de consulta).

    Parametros
    ----------
    df_pool : DataFrame que incluye tanto el pool de referencia como la
        entidad de consulta (la entidad de consulta debe estar presente
        como una fila más).
    stats : columnas a usar en la comparación.
    columna_id : columna que identifica a cada entidad (p. ej. "jugador").
    id_query : valor de `columna_id` de la entidad a comparar contra el resto.
    pesos : ver `ComparadorSimilitud.hybrid`.

    Returns
    -------
    pd.DataFrame, ranking ordenado por similitud (ver `armar_ranking`).

    Examples
    --------
    >>> import pandas as pd
    >>> from statsim import jugadores_similares
    >>> df = pd.DataFrame({
    ...     "jugador": ["A", "B", "C"],
    ...     "goles_90": [0.4, 0.5, 0.1],
    ...     "asistencias_90": [0.2, 0.3, 0.05],
    ... })
    >>> jugadores_similares(df, ["goles_90", "asistencias_90"], "jugador", "A")
    """
    fila_query = df_pool[df_pool[columna_id].astype(str).str.lower() == id_query.lower()]
    if fila_query.empty:
        raise ValueError(
            f"No se encontró ninguna fila con {columna_id!r} == {id_query!r} en df_pool!"
        )
    stats_query = fila_query.iloc[0][stats].to_dict()

    comparador = ComparadorSimilitud().fit(df_pool, stats)
    cat_pool = comparador.categorizar_dataframe(df_pool)
    norm_pool = comparador.normalizar_dataframe(df_pool)
    cat_query = comparador.categorizar_jugador(stats_query)
    norm_query = comparador.normalizar_jugador(stats_query)

    scores = calcular_similitud(comparador, cat_pool, cat_query, norm_pool, norm_query, pesos=pesos)
    return armar_ranking(df_pool, scores, columna_id, id_query=id_query)
