"""
Tests para statsim.comparador — casos de comportamiento normal y casos límite
(vectores idénticos, opuestos, con NaN, con desvío 0).
"""

import numpy as np
import pandas as pd
import pytest

from statsim import ComparadorSimilitud


@pytest.fixture
def df_pool():
    # Las dos stats NO están perfectamente correlacionadas a propósito: si lo
    # estuvieran, el vector normalizado de cada jugador sería constante
    # (mismo z-score en ambas), lo que dispara el caso límite de sim_pearson
    # (correlación indefinida para un vector constante) incluso al comparar
    # un jugador contra sí mismo.
    return pd.DataFrame({
        "jugador": ["A", "B", "C", "D", "E", "F"],
        "goles_90": [0.1, 0.35, 0.4, 0.7, 0.75, 1.1],
        "pases_90": [25, 40, 65, 70, 100, 115],
    })


@pytest.fixture
def comparador(df_pool):
    return ComparadorSimilitud().fit(df_pool, ["goles_90", "pases_90"])


class TestFit:
    def test_marca_fitted(self, comparador):
        assert comparador.fitted is True

    def test_calcula_umbrales_para_cada_stat(self, comparador):
        assert set(comparador.umbrales.keys()) == {"goles_90", "pases_90"}

    def test_ignora_stat_inexistente_en_el_pool(self, df_pool):
        comp = ComparadorSimilitud().fit(df_pool, ["goles_90", "stat_que_no_existe"])
        assert "stat_que_no_existe" not in comp.umbrales

    def test_metodos_fallan_sin_fit_previo(self):
        comp = ComparadorSimilitud()
        with pytest.raises(RuntimeError):
            comp.categorizar_jugador({"goles_90": 0.5})


class TestCategorizacion:
    def test_valor_minimo_da_categoria_menos_tres(self, comparador):
        cat = comparador.categorizar_jugador({"goles_90": 0.1, "pases_90": 20})
        assert cat[0] == -3
        assert cat[1] == -3

    def test_valor_maximo_da_categoria_tres(self, comparador):
        cat = comparador.categorizar_jugador({"goles_90": 1.1, "pases_90": 120})
        assert cat[0] == 3
        assert cat[1] == 3

    def test_nan_da_categoria_neutral(self, comparador):
        cat = comparador.categorizar_jugador({"goles_90": np.nan, "pases_90": 60})
        assert cat[0] == 0

    def test_stat_faltante_en_dict_da_categoria_neutral(self, comparador):
        cat = comparador.categorizar_jugador({"pases_90": 60})
        assert cat[0] == 0

    def test_dataframe_da_misma_forma_que_pool(self, comparador, df_pool):
        cat = comparador.categorizar_dataframe(df_pool)
        assert cat.shape == (6, 2)

    def test_categorizar_dataframe_coincide_con_categorizar_jugador(self, comparador, df_pool):
        cat_df = comparador.categorizar_dataframe(df_pool)
        for i, row in df_pool.iterrows():
            cat_individual = comparador.categorizar_jugador(row.to_dict())
            np.testing.assert_array_equal(cat_df[i], cat_individual)


class TestNormalizacion:
    def test_valor_igual_a_la_media_da_z_score_cero(self, comparador):
        media_goles = comparador.umbrales["goles_90"].mean
        media_pases = comparador.umbrales["pases_90"].mean
        norm = comparador.normalizar_jugador({"goles_90": media_goles, "pases_90": media_pases})
        np.testing.assert_allclose(norm, [0.0, 0.0], atol=1e-9)

    def test_outlier_extremo_se_recorta_a_tres(self, comparador):
        norm = comparador.normalizar_jugador({"goles_90": 100, "pases_90": 70})
        assert norm[0] == 3.0

    def test_outlier_extremo_negativo_se_recorta_a_menos_tres(self, comparador):
        norm = comparador.normalizar_jugador({"goles_90": -100, "pases_90": 70})
        assert norm[0] == -3.0

    def test_nan_da_cero(self, comparador):
        norm = comparador.normalizar_jugador({"goles_90": np.nan, "pases_90": 70})
        assert norm[0] == 0.0

    def test_std_cero_da_cero_sin_error(self):
        df = pd.DataFrame({"stat_constante": [5, 5, 5, 5]})
        comp = ComparadorSimilitud().fit(df, ["stat_constante"])
        norm = comp.normalizar_jugador({"stat_constante": 5})
        assert norm[0] == 0.0

    def test_normalizar_dataframe_coincide_con_normalizar_jugador(self, comparador, df_pool):
        norm_df = comparador.normalizar_dataframe(df_pool)
        for i, row in df_pool.iterrows():
            norm_individual = comparador.normalizar_jugador(row.to_dict())
            np.testing.assert_allclose(norm_df[i], norm_individual)


class TestMetricasDeSimilitud:
    def test_vectores_identicos_dan_similitud_uno(self, comparador):
        v = np.array([1.0, -2.0, 0.5])
        assert comparador.sim_mae(v, v) == pytest.approx(1.0)
        assert comparador.sim_euclidiana(v, v) == pytest.approx(1.0)
        assert comparador.sim_ordinal(v, v) == pytest.approx(1.0)

    def test_vectores_en_extremos_opuestos_dan_similitud_cero(self, comparador):
        a = np.array([3.0, 3.0, 3.0])
        b = np.array([-3.0, -3.0, -3.0])
        assert comparador.sim_mae(a, b) == pytest.approx(0.0)
        assert comparador.sim_euclidiana(a, b) == pytest.approx(0.0)
        assert comparador.sim_ordinal(a, b) == pytest.approx(0.0)

    def test_sim_mae_nunca_es_negativo_en_el_peor_caso(self, comparador):
        # Antes del fix de escala (dividir por 3 en vez de 6), este caso daba -1.
        a = np.array([3.0, 3.0])
        b = np.array([-3.0, -3.0])
        assert comparador.sim_mae(a, b) >= 0.0

    def test_pearson_vector_constante_da_neutral(self, comparador):
        a = np.array([1.0, 1.0, 1.0])
        b = np.array([1.0, 2.0, 3.0])
        assert comparador.sim_pearson(a, b) == 0.5

    def test_pearson_correlacion_perfecta_positiva(self, comparador):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([10.0, 20.0, 30.0])
        assert comparador.sim_pearson(a, b) == pytest.approx(1.0)

    def test_pearson_correlacion_perfecta_negativa(self, comparador):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([-1.0, -2.0, -3.0])
        assert comparador.sim_pearson(a, b) == pytest.approx(0.0)

    def test_todas_las_metricas_acotadas_entre_cero_y_uno(self, comparador, df_pool):
        cat_pool = comparador.categorizar_dataframe(df_pool)
        norm_pool = comparador.normalizar_dataframe(df_pool)
        for i in range(len(df_pool)):
            for j in range(len(df_pool)):
                assert 0.0 <= comparador.sim_mae(norm_pool[i], norm_pool[j]) <= 1.0
                assert 0.0 <= comparador.sim_euclidiana(norm_pool[i], norm_pool[j]) <= 1.0
                assert 0.0 <= comparador.sim_pearson(norm_pool[i], norm_pool[j]) <= 1.0
                assert 0.0 <= comparador.sim_ordinal(cat_pool[i], cat_pool[j]) <= 1.0


class TestHybrid:
    def test_jugador_contra_si_mismo_da_similitud_maxima(self, comparador, df_pool):
        fila = df_pool.iloc[0].to_dict()
        cat = comparador.categorizar_jugador(fila)
        norm = comparador.normalizar_jugador(fila)
        assert comparador.hybrid(cat, cat, norm, norm) == pytest.approx(1.0)

    def test_pesos_personalizados_cambian_el_resultado(self, comparador, df_pool):
        a = df_pool.iloc[0].to_dict()
        b = df_pool.iloc[3].to_dict()
        cat_a, cat_b = comparador.categorizar_jugador(a), comparador.categorizar_jugador(b)
        norm_a, norm_b = comparador.normalizar_jugador(a), comparador.normalizar_jugador(b)

        default = comparador.hybrid(cat_a, cat_b, norm_a, norm_b)
        custom = comparador.hybrid(
            cat_a, cat_b, norm_a, norm_b,
            pesos={"mae": 0.1, "euclidiana": 0.1, "pearson": 0.7, "ordinal": 0.1},
        )
        assert default != pytest.approx(custom)

    def test_pesos_deben_sumar_para_dar_score_acotado(self, comparador, df_pool):
        a = df_pool.iloc[0].to_dict()
        b = df_pool.iloc[5].to_dict()
        cat_a, cat_b = comparador.categorizar_jugador(a), comparador.categorizar_jugador(b)
        norm_a, norm_b = comparador.normalizar_jugador(a), comparador.normalizar_jugador(b)
        score = comparador.hybrid(cat_a, cat_b, norm_a, norm_b)
        assert 0.0 <= score <= 1.0
