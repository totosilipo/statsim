<!--
  CÓMO USAR ESTE ARCHIVO
  ======================
  Este es un template para documentar casos de uso reales de statsim.
  Los bloques como este (comentarios HTML) NO se muestran cuando GitHub
  renderiza el Markdown — podés dejarlos ahí como guía sin que ensucien
  la vista final, o borrarlos una vez que termines de completar.

  Para cada caso de éxito nuevo:
    1. Copiá el bloque "## Caso N: ..." completo (desde el título ## hasta
       el separador ---) y pegalo al final, antes del cierre del archivo.
    2. Reemplazá todo lo que está entre corchetes [ASÍ].
    3. Para las imágenes: subilas a una carpeta `docs/casos_de_exito/imgs/`
       dentro del repo, y referencialas con ruta relativa, ej:
       ![Descripción](casos_de_exito/imgs/nombre_de_la_imagen.png)
    4. Actualizá el índice de arriba con el nuevo caso.
    5. Borrá este bloque de instrucciones si el archivo ya tiene varios
       casos y preferís que quede más limpio (opcional).
-->

# Casos de éxito

Ejemplos reales de uso de `statsim` para identificar jugadores similares,
con el contexto de la búsqueda, los resultados obtenidos, y una lectura de
por qué el resultado tuvo sentido.


<!--
  ÍNDICE
  ======
  Mantené este índice actualizado a mano a medida que agregues casos.
  Cada línea es un link interno al título de la sección correspondiente
  (GitHub genera el ancla automáticamente a partir del título, en
  minúsculas y con guiones en vez de espacios).
-->

## Índice

- [Caso 1: Título del caso](#caso-1-título-del-caso)

---

<!--
  ═══════════════════════════════════════════════════════════════
  TEMPLATE DE CASO — copiar todo este bloque para un caso nuevo
  ═══════════════════════════════════════════════════════════════
-->

## Caso 1: [Título del caso, ej. "Buscando un reemplazo de perfil similar para X"]

**Fecha:** [mes y año, ej. Agosto 2026]
**Pool utilizado:** [ej. "Delanteros, Primera Nacional, temporada 2025/26, +900 minutos jugados"]
**Tamaño del pool:** [ej. "47 jugadores"]

### Contexto

<!--
  Contá acá la situación real: ¿qué se necesitaba resolver? ¿Por qué se
  recurrió a una comparación estadística en vez de (o además de) scouting
  tradicional? 2-4 oraciones alcanzan.
-->

[Describí acá el contexto de la búsqueda: qué jugador se quería comparar,
qué se buscaba lograr, y por qué.]

### Configuración utilizada

<!--
  Mostrá el código real (o una versión simplificada) que usaste. Esto le
  da credibilidad al caso y le sirve de ejemplo a cualquiera que lea el
  repo. Si usaste pesos personalizados en vez de los del híbrido por
  defecto, esa es información valiosa para incluir acá.
-->

```python
from statsim import jugadores_similares
import pandas as pd

df = pd.read_csv("[nombre_del_archivo].csv")

ranking = jugadores_similares(
    df_pool=df,
    stats=[
        "[stat_1]",
        "[stat_2]",
        "[stat_3]",
    ],
    columna_id="jugador",
    id_query="[Nombre del jugador de consulta]",
)
```

### Resultados

<!--
  Pegá acá la tabla de resultados (top 5-10 alcanza, no hace falta el
  pool completo). Podés copiar el output de pandas directo, o armar una
  tabla Markdown más prolija a mano. Ejemplo de tabla Markdown:

  | Jugador | Similitud | sim_mae | sim_euclidiana | sim_pearson | sim_ordinal |
  |---|---|---|---|---|---|
  | Fulano   | 87.3 | 90.1 | 88.5 | 75.0 | 83.3 |
  | Mengano  | 81.0 | 85.2 | 80.1 | 70.0 | 77.8 |
-->

| Jugador | Similitud | sim_mae | sim_euclidiana | sim_pearson | sim_ordinal |
|---|---|---|---|---|---|
| [Jugador A] | [00.0] | [00.0] | [00.0] | [00.0] | [00.0] |
| [Jugador B] | [00.0] | [00.0] | [00.0] | [00.0] | [00.0] |
| [Jugador C] | [00.0] | [00.0] | [00.0] | [00.0] | [00.0] |

<!--
  Espacio para capturas de pantalla, gráficos, o cualquier imagen de
  apoyo (por ejemplo, un radar chart comparando los dos jugadores).
  Subí la imagen a docs/casos_de_exito/imgs/ y referenciala así:
-->

![Descripción de la imagen](casos_de_exito/imgs/[nombre_de_archivo].png)

### Lectura del resultado

<!--
  Esta es la parte más valiosa del caso: ¿el resultado coincidió con lo
  que esperaba un ojo experto/scout? ¿Hubo alguna sorpresa? ¿El jugador
  que salió primero terminó siendo una buena sugerencia en la práctica
  (por ejemplo, si se terminó fichando o recomendando)?

  Sé honesto acá — un caso donde el modelo "casi" acierta, o donde hubo
  que ajustar el pool o las stats para llegar a un resultado útil, es tan
  valioso para el repo como uno perfecto. Le muestra a otros usuarios
  cómo iterar con la herramienta en la práctica.
-->

[Escribí acá tu análisis: ¿tuvo sentido el resultado? ¿Qué aprendiste
sobre cómo armar el pool o elegir las stats para este tipo de búsqueda?
¿Cambiarías algo la próxima vez?]

### Conclusión / aprendizaje

<!--
  1-2 oraciones que resuman el take-away principal de este caso, para
  alguien que solo lee esta última parte sin ir al detalle de arriba.
-->

[Resumen breve del aprendizaje principal de este caso.]

---

<!--
  ═══════════════════════════════════════════════════════════════
  Fin del template. Copiá el bloque "## Caso N: ..." de arriba para
  agregar un caso nuevo, y no te olvides de sumarlo al índice.
  ═══════════════════════════════════════════════════════════════
-->
