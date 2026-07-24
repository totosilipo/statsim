"""
statsim — Comparador de similitud estadística para fútbol
===========================================================

Librería para calcular qué tan parecidas son dos jugadores en base a un conjunto de estadísticas numéricas,
usando un enfoque basado en percentiles y múltiples métricas de similitud
combinadas.

Ver README.md y docs/METODOLOGIA.md para el detalle matemático completo.

API pública
-----------
- ComparadorSimilitud : clase principal (fit, categorizar, normalizar, métricas)
- UmbralesPercentil   : estructura de datos con los percentiles calculados
- calcular_similitud  : calcular las 4 métricas + híbrido para un pool completo
- armar_ranking       : construir la tabla de resultados ordenada
- jugadores_similares : atajo de alto nivel, un solo llamado end-to-end
"""

from .comparador import ComparadorSimilitud, UmbralesPercentil
from .ranking import calcular_similitud, armar_ranking, jugadores_similares

__version__ = "1.0.0"

__all__ = [
    "ComparadorSimilitud",
    "UmbralesPercentil",
    "calcular_similitud",
    "armar_ranking",
    "jugadores_similares",
]
