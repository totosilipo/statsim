"""
Ejemplo básico de uso de statsim.

Corré este archivo directamente para ver el pipeline completo en acción:

    python ejemplos/ejemplo_basico.py
"""

import pandas as pd
from statsim import ComparadorSimilitud, calcular_similitud, armar_ranking, jugadores_similares


def ejemplo_atajo_rapido():
    """La forma más simple de usar la librería: un solo llamado."""
    print("=" * 70)
    print("EJEMPLO 1: jugadores_similares() — atajo de alto nivel")
    print("=" * 70)

    df = pd.DataFrame({
        "jugador": ["Sosa", "Pereyra", "Cañete", "Duarte", "Ibarra", "Funes"],
        "goles_90": [0.10, 0.30, 0.50, 0.70, 0.90, 1.10],
        "asistencias_90": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55],
        "regates_90": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    })

    ranking = jugadores_similares(
        df_pool=df,
        stats=["goles_90", "asistencias_90", "regates_90"],
        columna_id="jugador",
        id_query="Duarte",
    )
    print(ranking[["jugador", "similitud", "sim_mae", "sim_euclidiana", "sim_pearson", "sim_ordinal"]])
    print()


def ejemplo_paso_a_paso():
    """
    Mismo resultado que el ejemplo anterior, pero usando la API de bajo
    nivel para ver cada paso intermedio del pipeline.
    """
    print("=" * 70)
    print("EJEMPLO 2: pipeline paso a paso")
    print("=" * 70)

    df_pool = pd.DataFrame({
        "jugador": ["Sosa", "Pereyra", "Cañete", "Duarte", "Ibarra", "Funes"],
        "goles_90": [0.10, 0.30, 0.50, 0.70, 0.90, 1.10],
        "asistencias_90": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55],
        "regates_90": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    })
    stats = ["goles_90", "asistencias_90", "regates_90"]

    # 1. Ajustar el comparador al pool
    comparador = ComparadorSimilitud().fit(df_pool, stats)

    # 2. Categorizar y normalizar todo el pool
    cat_pool = comparador.categorizar_dataframe(df_pool)
    norm_pool = comparador.normalizar_dataframe(df_pool)

    # 3. Preparar al jugador de consulta (no hace falta que esté en el pool)
    query = {"goles_90": 0.75, "asistencias_90": 0.40, "regates_90": 2.6}
    cat_query = comparador.categorizar_jugador(query)
    norm_query = comparador.normalizar_jugador(query)

    print("Categorías del query:", cat_query)
    print("Z-scores del query:  ", norm_query.round(3))
    print()

    # 4. Calcular similitud contra todo el pool
    scores = calcular_similitud(comparador, cat_pool, cat_query, norm_pool, norm_query)

    # 5. Armar el ranking final
    ranking = armar_ranking(df_pool, scores, columna_id="jugador")
    print(ranking[["jugador", "similitud"]])
    print()


def ejemplo_pesos_custom():
    """Cómo experimentar con pesos distintos a los del híbrido por defecto."""
    print("=" * 70)
    print("EJEMPLO 3: pesos personalizados (más peso a la forma, menos a magnitud)")
    print("=" * 70)

    df = pd.DataFrame({
        "jugador": ["Sosa", "Pereyra", "Cañete", "Duarte", "Ibarra", "Funes"],
        "goles_90": [0.10, 0.30, 0.50, 0.70, 0.90, 1.10],
        "asistencias_90": [0.05, 0.15, 0.25, 0.35, 0.45, 0.55],
        "regates_90": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    })

    pesos_forma = {"mae": 0.15, "euclidiana": 0.15, "pearson": 0.55, "ordinal": 0.15}

    ranking = jugadores_similares(
        df_pool=df,
        stats=["goles_90", "asistencias_90", "regates_90"],
        columna_id="jugador",
        id_query="Duarte",
        pesos=pesos_forma,
    )
    print(ranking[["jugador", "similitud"]])


if __name__ == "__main__":
    ejemplo_atajo_rapido()
    ejemplo_paso_a_paso()
    ejemplo_pesos_custom()
