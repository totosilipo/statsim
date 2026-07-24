"""Tests para statsim.ranking — flujo de alto nivel end-to-end."""

import pandas as pd
import pytest

from statsim import jugadores_similares, ComparadorSimilitud, calcular_similitud, armar_ranking


@pytest.fixture
def df_pool():
    # Stats no perfectamente correlacionadas — ver comentario en
    # test_comparador.py sobre por qué esto importa para sim_pearson.
    return pd.DataFrame({
        "jugador": ["Ana", "Beto", "Caro", "Dani", "Eli", "Fede"],
        "goles_90": [0.1, 0.35, 0.4, 0.7, 0.75, 1.1],
        "pases_90": [25, 40, 65, 70, 100, 115],
    })


class TestJugadoresSimilares:
    def test_excluye_al_propio_jugador_de_consulta(self, df_pool):
        ranking = jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "Dani")
        assert "Dani" not in ranking["jugador"].values

    def test_devuelve_todas_las_columnas_de_similitud(self, df_pool):
        ranking = jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "Dani")
        for col in ["sim_mae", "sim_euclidiana", "sim_pearson", "sim_ordinal", "similitud"]:
            assert col in ranking.columns

    def test_esta_ordenado_de_mayor_a_menor_similitud(self, df_pool):
        ranking = jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "Dani")
        valores = ranking["similitud"].tolist()
        assert valores == sorted(valores, reverse=True)

    def test_sim_mae_identifica_a_los_vecinos_inmediatos(self, df_pool):
        # sim_mae mide distancia pura de magnitud: Dani (0.7 goles) tiene
        # como vecinos directos en valor crudo a Caro (0.4) y Eli (0.75).
        # Nota: el híbrido completo (columna "similitud") mezcla esto con
        # sim_pearson (forma del patrón), por lo que el orden final puede
        # no coincidir exactamente con la cercanía en valor crudo — eso es
        # comportamiento esperado, no un bug. Por eso este test valida
        # sim_mae específicamente, no la columna "similitud".
        ranking = jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "Dani")
        top_2_por_mae = set(ranking.sort_values("sim_mae", ascending=False).head(2)["jugador"])
        assert top_2_por_mae == {"Caro", "Eli"}

    def test_id_query_inexistente_lanza_error_claro(self, df_pool):
        with pytest.raises(ValueError):
            jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "NoExiste")

    def test_busqueda_de_id_query_ignora_mayusculas(self, df_pool):
        ranking = jugadores_similares(df_pool, ["goles_90", "pases_90"], "jugador", "DANI")
        assert "Dani" not in ranking["jugador"].values


class TestArmarRanking:
    def test_sin_id_query_no_excluye_a_nadie(self, df_pool):
        comparador = ComparadorSimilitud().fit(df_pool, ["goles_90", "pases_90"])
        cat_pool = comparador.categorizar_dataframe(df_pool)
        norm_pool = comparador.normalizar_dataframe(df_pool)
        cat_query = comparador.categorizar_jugador(df_pool.iloc[0].to_dict())
        norm_query = comparador.normalizar_jugador(df_pool.iloc[0].to_dict())

        scores = calcular_similitud(comparador, cat_pool, cat_query, norm_pool, norm_query)
        ranking = armar_ranking(df_pool, scores, columna_id="jugador")
        assert len(ranking) == len(df_pool)
