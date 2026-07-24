# Contribuir a statsim

¡Gracias por tu interés en contribuir! La idea de este proyecto es que crezca
con aportes de la comunidad de fútbol analytics.

## Cómo reportar un bug

Abrí un issue con:
- Versión de `statsim` y de Python
- Un ejemplo mínimo reproducible (un DataFrame chico alcanza)
- Qué esperabas que pasara vs. qué pasó

## Cómo proponer una mejora

Antes de escribir código, abrí un issue describiendo la idea — sobre todo si
implica cambiar el comportamiento por defecto de las métricas o los pesos
del score híbrido, ya que eso afecta a cualquiera que ya esté usando la
librería.

Ideas ya identificadas como candidatas razonables (ver
`docs/METODOLOGIA.md`, sección "Posibles extensiones"):

- Vectorización con numpy puro de `calcular_similitud` para pools grandes
- Ponderación por estadística individual dentro del comparador
- Validación formal de los pesos del score híbrido contra un benchmark
- Soporte opcional para tratamiento de estadísticas correlacionadas

## Setup de desarrollo

```bash
git clone https://github.com/<totosilipo>/statsim.git
cd statsim
pip install -e ".[dev]"
pytest
```

## Estándares de código

- Los nombres públicos (clases, funciones, docstrings) van en español, para
  mantener consistencia con el resto del proyecto.
- Toda función pública nueva necesita un docstring con `Parameters` y
  `Returns` explícitos, siguiendo el estilo del resto del código.
- Cualquier cambio en el comportamiento numérico de una métrica existente
  (fórmulas, pesos por defecto, límites de clipping) necesita tests que
  cubran el caso anterior y el nuevo, y debe documentarse en
  `docs/METODOLOGIA.md`.

## Código de conducta

Sé respetuoso. Este es un proyecto chico hecho por y para gente que labura
con datos de fútbol — la idea es que sea un espacio colaborativo, no
competitivo.
