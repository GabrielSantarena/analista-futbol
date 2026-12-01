# ⚽ Analista de datos de fútbol con Python

Proyecto completo de análisis de fútbol con datos abiertos: extracción robusta, limpieza con pandas y numpy, un **modelo propio de expected goals (xG)**, visualizaciones de scouting y un **dashboard en Streamlit**.

Cubre los 8 módulos del curso *Analista de datos de fútbol con Python*, con código que funciona sobre datos reales: **~1.800 partidos y 43.000 tiros** de StatsBomb Open Data.

## Uso rápido: ligas actuales y prode

1. Instalá **Python 3.10 o más nuevo** desde [python.org](https://www.python.org/downloads/). En Windows, tildá **"Add python.exe to PATH"** en el instalador.
2. Descomprimí el proyecto.
3. Doble clic en **`actualizar.bat`** (Windows) o corré `./actualizar.sh` (Mac/Linux).
   - La primera vez instala las librerías (unos minutos).
   - Baja resultados, cuotas y próximos partidos de 14 ligas, entrena el modelo y arma `dashboard.html`.
   - Al terminar abre el dashboard solo.
4. Antes de cada fecha, repetí el paso 3.

El dashboard muestra solo las ligas actuales. Para sumar los torneos terminados (Mundial 2022, Copa América 2024, Euro 2024) y la calculadora de xG: `python scripts/05_exportar_html.py --con-torneos`.

## Resultados del modelo de xG

Entrenado con ligas europeas (Premier, La Liga, Serie A y Ligue 1 2015/16 más partidos de Bundesliga) y evaluado en **3.520 tiros** del Mundial 2022, la Copa América 2024 y la Euro 2024, que el modelo nunca vio:

| Modelo | Log loss ↓ | Brier ↓ | AUC ↑ | xG total (345 goles reales) |
|---|---|---|---|---|
| Reglas fijas (0,6 / 0,3 / 0,05) | 0,377 | 0,118 | 0,730 | 865 |
| Logística con distancia y ángulo | 0,280 | 0,079 | 0,749 | 383 |
| **Modelo propio** (logística + gradient boosting) | **0,253** | **0,072** | **0,812** | **364** |
| xG oficial de StatsBomb (referencia) | 0,250 | 0,071 | 0,817 | 351 |

## Ligas actuales y prode (`futbol/ligas.py`)

Con `python scripts/04_ligas.py` se bajan de [football-data.co.uk](https://www.football-data.co.uk) los resultados y cuotas de la temporada actual y se predicen los próximos partidos:

- **35 ligas disponibles:** Argentina, Brasil, Chile, Colombia, México, MLS, Japón y otras 12 ligas "nuevas"; y 17 divisiones europeas (Premier, Championship, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, Portugal, Bélgica, Turquía, Escocia, segundas divisiones…).
- **Europa trae xG por partido** desde 2026/27, además de tiros y tiros al arco. Las demás ligas traen goles y cuotas de cierre.
- **Modelo Poisson** de ataque/defensa por equipo, con ventaja de local, más peso a lo reciente, mezcla de goles y xG cuando hay, y un ajuste de empates calibrado por liga.
- **Para cada próximo partido:** probabilidad de 1, X y 2; comparación con las cuotas sin margen; consejo de 1X2 y de doble oportunidad; los 3 marcadores más probables; +1,5 / +2,5 / +3,5 goles; ambos marcan; valla invicta de cada equipo; y si alguno gana por 2 o más.

**Todas las ligas:** en el dashboard, la opción "Todas las ligas" (la primera) junta los próximos partidos de todas las ligas, separados por día (Hoy, Mañana…) y ordenados por horario, en hora argentina.

**En el celular:** `dashboard.html` funciona en el navegador del teléfono. Generalo en la PC con `actualizar.bat` y pasalo al celu (WhatsApp, Drive, cable); abrilo con Chrome. Para que se actualice sin pasar el archivo, subilo a GitHub Pages y guardá el link en la pantalla de inicio.
- **Backtest:** simula la temporada semana a semana para medir el acierto del modelo contra el favorito de las casas.

Por defecto baja ARG, BRA, CHL, COL, MEX, USA y las 8 ligas europeas principales. Opciones: `--ligas ARG E0 SP1` o `--todas`. Los CSV se actualizan cada 2-3 días: correlo antes de cada fecha.

## Qué tiene

| Módulo del curso | Dónde está |
|---|---|
| 1 · Python y Colab | `notebooks/analista_futbol.ipynb` (listo para Colab) |
| 2 · pandas y numpy | `futbol/limpieza.py`: calidad de datos, tipos optimizados, media móvil, min-max, z-score, percentiles |
| 3 · StatsBomb, FBref y Understat | `futbol/extraccion.py`: `StatsBomb`, `fbref_tabla`, `understat_liga`; `futbol/limpieza.py`: `unir_fuentes` |
| 4 · Extracción sin bloqueos | `futbol/extraccion.py`: `ClienteHTTP` con headers, pausas aleatorias, backoff exponencial, `Retry-After`, logging y caché |
| 5 · Modelo de xG | `futbol/xg.py` + `scripts/02_entrenar.py` |
| 6 · matplotlib y mplsoccer | `futbol/visual.py`: mapa de tiros, densidad, red de pases, mapa de calor, dispersión |
| 7 · Radar y mapas de tiros avanzados | `futbol/visual.py`: radar comparativo, pizza de percentiles, xG flow |
| 8 · Dashboard en Streamlit | `app/app.py` |

**Métricas por jugador** (cada 90 minutos y percentil por posición): npxG, xA, pases clave, pases progresivos, pases al área, conducciones progresivas, regates, quites, intercepciones, recuperaciones, presiones y % de pases.

## Cómo usarlo

```bash
pip install -r requirements.txt

# Opcional: regenerar todo desde cero (~3 minutos)
python scripts/01_descargar.py    # baja StatsBomb y arma las tablas
python scripts/02_entrenar.py     # entrena y evalúa el xG
python scripts/03_agregados.py    # tablas por jugador, equipo y partido

# Ligas actuales y predicciones para el prode (~1-2 minutos)
python scripts/04_ligas.py

# Dashboard en un solo HTML (doble clic para abrirlo)
python scripts/05_exportar_html.py

# o la app de Streamlit
streamlit run app/app.py
```

Los datos procesados ya vienen en `data/` y el modelo en `modelos/`, así que la app y el notebook andan sin regenerar nada.

**En Google Colab:** abrí `notebooks/analista_futbol.ipynb` y corré la primera celda sacándole los `#` (clona el repo e instala lo necesario).

**FBref y Understat:** las funciones están listas, pero esos sitios limitan los pedidos. Corrélas desde tu PC o Colab, con las pausas por defecto, y solo para uso personal. Desde enero de 2026 FBref ya no publica xG ni estadísticas avanzadas (Opta se las retiró); Understat sigue teniendo xG de las 5 grandes ligas y Rusia.

## Dashboard en HTML (sin instalar nada)

```bash
python scripts/05_exportar_html.py     # → dashboard.html
```

Genera **un solo archivo** con todos los datos adentro: se abre con doble clic en cualquier navegador (también en el celular), funciona sin internet y se puede mandar por WhatsApp o subir a GitHub Pages. Tiene las mismas secciones que la app de Streamlit: Ligas y prode, Partidos, Equipos, Jugadores, Calculadora de xG (tocás la cancha) y El modelo. Para actualizarlo, corré `04_ligas.py` y después `05_exportar_html.py`.

## El dashboard (Streamlit)

- **Ligas y prode:** próximos partidos con probabilidades del modelo y del mercado, consejo 1X2 y doble oportunidad, tabla con xG, fuerza de los equipos, evolución de cada equipo y acierto del modelo.
- **Partido:** xG acumulado minuto a minuto, mapa de tiros de cada equipo y red de pases.
- **Equipos:** xG a favor y en contra por partido, cuadrante de dominio y evolución con media móvil.
- **Jugadores:** ranking filtrable por posición y minutos, pizza de percentiles, mapa de calor, mapa de tiros y radar comparativo.
- **Calculadora de xG:** elegís posición, parte del cuerpo, técnica, pase previo y rivales, y el modelo da la probabilidad de gol.
- **El modelo:** métricas, curva de calibración e importancia de variables.

Para publicarlo gratis: subí el repo a GitHub, entrá a [share.streamlit.io](https://share.streamlit.io) y elegí `app/app.py`.

## Estructura

```
futbol/              paquete reutilizable
  extraccion.py      ClienteHTTP, StatsBomb, FBref, Understat
  limpieza.py        normalización, unión de fuentes, numpy aplicado
  features.py        tiros, minutos, acciones, red de pases, toques
  xg.py              modelos de xG, evaluación y calibración
  ligas.py           ligas actuales, tablas, modelo Poisson y backtest
  visual.py          todos los gráficos
scripts/             pipeline de datos (01 a 04) y generador del notebook
tests/               pruebas del módulo de ligas (python tests/test_ligas.py)
notebooks/           recorrido módulo por módulo, ya ejecutado
app/app.py           dashboard Streamlit
app/plantilla.html   plantilla del dashboard HTML (gráficos en JavaScript, sin librerías externas)
dashboard.html       dashboard listo para abrir
data/                tablas procesadas (parquet)
modelos/             modelo entrenado
```

## Limitaciones

- Los torneos de selecciones tienen pocos partidos por jugador: los percentiles usan solo jugadores con 180+ minutos y conviene leerlos con cuidado.
- Las posiciones se agrupan según la posición más frecuente en StatsBomb.
- La red de pases usa solo el 11 inicial hasta el primer cambio de cada equipo.
- El modelo de ligas no sabe de lesiones, rotaciones ni copas: cuando se aleja mucho de las cuotas, suele tener razón el mercado.
- En las ligas sin xG (Argentina, Brasil, etc.) el modelo usa solo goles, que es más ruidoso.

## Datos y licencia

[StatsBomb Open Data](https://github.com/statsbomb/open-data): uso no comercial, con atribución a StatsBomb.
[football-data.co.uk](https://www.football-data.co.uk): resultados, estadísticas y cuotas de libre descarga.

---
Proyecto de **Gabriel Santarena** · Tecnicatura Universitaria en Programación, UTN Facultad Regional San Rafael.

## Estadísticas extra de América (API-Football)

Football-data.co.uk no trae córners, tarjetas ni remates de Argentina, Brasil, México, Chile, Colombia y
Estados Unidos. Para esas ligas, `scripts/06_recolectar_api.py` los baja de API-Football (plan gratis) una vez
por día con el workflow **Recolectar estadísticas**, y los guarda en la rama `datos-api`. El plan gratis
solo deja pedir partidos de ayer, hoy y mañana, así que los datos se van juntando de a poco: cuando una liga
tiene unos 30 partidos con estadísticas, la página empieza a mostrar sus córners y tarjetas.

Necesita la clave guardada como secreto del repo: `API_FOOTBALL_KEY`.
