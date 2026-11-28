"""Genera notebooks/analista_futbol.ipynb (módulo por módulo del curso)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    C.append(nbf.v4.new_code_cell(t.strip()))


md("""
# ⚽ Analista de datos de fútbol con Python — proyecto completo

Este notebook recorre los **8 módulos del curso** con datos reales y código que funciona.
Cada sección usa el paquete `futbol/` del proyecto, así el notebook queda corto y el código es reutilizable.

| Módulo | Qué hacemos acá |
|---|---|
| 1 | Entorno, primeros pasos, cargar y explorar un CSV |
| 2 | pandas y numpy: filtros, columnas nuevas, groupby, pivot, media móvil, normalización, memoria |
| 3 | StatsBomb Open Data (JSON → DataFrame), FBref y Understat, unir fuentes |
| 4 | Extracción sin bloqueos: headers, pausas, reintentos con backoff, logging, caché |
| 5 | Modelo de xG: de las reglas fijas a regresión logística y gradient boosting |
| 6 | matplotlib y mplsoccer: líneas, barras, dispersión, mapas de tiros, red de pases |
| 7 | Radar, pizza de percentiles, xG flow y mapas de calor |
| 8 | Dashboard en Streamlit |

Datos: [StatsBomb Open Data](https://github.com/statsbomb/open-data) (uso no comercial).
""")

md("""
## Módulo 1 · Entorno y primeros pasos

**En Google Colab:** subí la carpeta del proyecto a tu Drive (o cloná tu repo) y corré la celda de abajo sacándole los `#`.
**En tu PC:** `pip install -r requirements.txt` y abrí este notebook desde la carpeta `notebooks/`.
""")
code("""
# --- Solo en Google Colab ---
# !git clone https://github.com/GabrielSantarena/analista-futbol.git
# %cd analista-futbol
# !pip install -q mplsoccer unidecode

import os, sys
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.max_columns", 30)
print("Python listo. pandas", pd.__version__, "| numpy", np.__version__)
""")
code("""
# Primer contacto: un CSV con los partidos de los tres torneos
partidos = pd.read_parquet("data/partidos_xg.parquet")
partidos.to_csv("data/partidos.csv", index=False)   # lo guardamos como CSV para practicar

df = pd.read_csv("data/partidos.csv")
df.head()
""")
code("""
df.info()
""")
code("""
df.describe().round(2)
""")

md("""
## Módulo 2 · pandas y numpy

### Selección y filtrado con `loc`, `iloc` y condiciones
""")
code("""
# Partidos donde el local hizo más de 2 goles (solo algunas columnas)
df.loc[df.goles_local > 2, ["competicion", "local", "visitante", "goles_local", "goles_visitante"]].head()
""")
code("""
# Primeras 5 filas y primeras 4 columnas por posición
df.iloc[:5, :4]
""")
code("""
# Filtros combinados con query(): partidos de Argentina
df.query("local == 'Argentina' or visitante == 'Argentina'")[["competicion", "fecha", "local", "goles_local", "goles_visitante", "visitante"]]
""")

md("### Columnas nuevas: vectorizadas y con `apply`")
code("""
df["diferencia_goles"] = df.goles_local - df.goles_visitante
df["diferencia_xg"] = (df.xg_local - df.xg_visitante).round(2)

def resultado(fila):
    if fila.goles_local > fila.goles_visitante:
        return "Local"
    if fila.goles_local == fila.goles_visitante:
        return "Empate"
    return "Visitante"

df["resultado"] = df.apply(resultado, axis=1)

# ¿Ganó el que generó más xG? (vectorizado con numpy, sin loops). Solo partidos con ganador.
con_ganador = df.diferencia_goles != 0
gano_xg = np.sign(df.diferencia_xg[con_ganador]) == np.sign(df.diferencia_goles[con_ganador])
print(f"En {con_ganador.sum()} partidos con ganador, ganó el que generó más xG en el {100 * gano_xg.mean():.0f}%")
df[["local", "visitante", "goles_local", "goles_visitante", "diferencia_xg", "resultado"]].head()
""")

md("### `groupby` y `pivot_table`")
code("""
df.groupby("competicion").agg(partidos=("match_id", "size"),
                              goles_por_partido=("goles_local", lambda s: (s + df.loc[s.index, "goles_visitante"]).mean()),
                              xg_por_partido=("xg_local", lambda s: (s + df.loc[s.index, "xg_visitante"]).mean())).round(2)
""")
code("""
pd.pivot_table(df, index="competicion", columns="resultado", values="match_id", aggfunc="count", fill_value=0)
""")

md("### numpy: media móvil y normalización (rachas de Argentina)")
code("""
from futbol.limpieza import media_movil, minmax, zscore

ep = pd.read_parquet("data/equipos_partido.parquet")
arg = ep[(ep.equipo == "Argentina")].sort_values("fecha").reset_index(drop=True)
arg["xg_media_movil_3"] = media_movil(arg.xg_favor.to_numpy(), 3)
arg["xg_norm_0_1"] = minmax(arg.xg_favor)
arg["xg_zscore"] = zscore(arg.xg_favor)
arg[["competicion", "fecha", "rival", "goles_favor", "xg_favor", "xg_media_movil_3", "xg_norm_0_1", "xg_zscore"]].round(2)
""")

md("### Calidad de datos y memoria")
code("""
from futbol.limpieza import resumen_calidad, optimizar_tipos

tiros = pd.read_parquet("data/tiros_xg.parquet")
display(resumen_calidad(tiros).head(8))

antes = tiros.memory_usage(deep=True).sum() / 1e6
despues = optimizar_tipos(tiros).memory_usage(deep=True).sum() / 1e6
print(f"Memoria: {antes:.1f} MB → {despues:.1f} MB con tipos optimizados")
""")

md("""
## Módulo 3 · Datos gratuitos de fútbol

### StatsBomb Open Data
Datos de eventos con coordenadas (cancha de 120 × 80). Los JSON vienen anidados: `pd.json_normalize` los aplana.
""")
code("""
from futbol.extraccion import StatsBomb, ClienteHTTP, configurar_logging
configurar_logging("data/errores_extraccion.log")

sb = StatsBomb()
comps = sb.competiciones()
comps[comps.competition_gender == "male"][["competition_id", "season_id", "competition_name", "season_name"]].tail(10)
""")
code("""
mundial = sb.partidos(43, 106)
final = mundial[mundial["competition_stage.name"] == "Final"].iloc[0]
print(final["home_team.home_team_name"], final.home_score, "-", final.away_score, final["away_team.away_team_name"])

eventos = sb.eventos(final.match_id)          # DataFrame plano
print(eventos.shape)
eventos[["minute", "type.name", "team.name", "player.name", "location"]].head(8)
""")
code("""
# Filtrar pases y contar por jugador
pases = eventos[eventos["type.name"] == "Pass"]
pases["player.name"].value_counts().head(8)
""")

md("""
### FBref y Understat (scraping respetuoso)
No tienen API oficial: hay que leer el HTML. El paquete trae dos funciones listas, que usan el cliente del módulo 4.
Corré estas celdas **en tu PC o en Colab**: los sitios limitan la cantidad de pedidos y piden pausas entre uno y otro.
""")
code("""
from futbol.extraccion import fbref_tabla, understat_liga

# En tu PC dejá el cliente por defecto (5 reintentos). Acá probamos una sola vez.
rapido = ClienteHTTP(cache_dir="cache/externo", pausa=(1, 2), max_reintentos=1)
try:
    understat, _, _ = understat_liga("EPL", 2025, cliente=rapido)
    display(understat[["player_name", "team_title", "games", "goals", "xG", "assists", "xA"]].head())
except Exception as e:
    print("No se pudo leer Understat desde este entorno:", type(e).__name__)
    print("En tu PC: jugadores, partidos, equipos = understat_liga('EPL', 2025)")
""")
code("""
try:
    fb = fbref_tabla("https://fbref.com/en/comps/9/shooting/Premier-League-Stats", tabla_id="stats_shooting", cliente=rapido)
    display(fb.head())
except Exception as e:
    print("No se pudo leer FBref desde este entorno:", type(e).__name__)
    print("En tu PC: fbref_tabla('https://fbref.com/en/comps/9/shooting/Premier-League-Stats', 'stats_shooting')")
""")

md("""
### Unir fuentes distintas
Cada fuente nombra distinto a los jugadores (`Lionel Andrés Messi Cuccittini` vs `Lionel Messi`) y a las columnas.
`estandarizar_columnas` homogeneiza los nombres de columnas y `unir_fuentes` cruza por una clave de nombre normalizada.
""")
code("""
from futbol.limpieza import estandarizar_columnas, normalizar_nombre, clave_jugador, unir_fuentes

# Ejemplo con una segunda fuente "estilo Understat" escrita a mano
externa = pd.DataFrame({"player_name": ["Lionel Messi", "Julián Álvarez", "Kylian Mbappé"],
                        "team_title": ["Argentina", "Argentina", "France"],
                        "xG": [6.1, 3.2, 6.4]})
externa = estandarizar_columnas(externa)
print([normalizar_nombre(n) for n in externa.jugador], "|", clave_jugador("Lionel Andrés Messi Cuccittini"))

jug = pd.read_parquet("data/jugadores_torneo.parquet")
sb_wc = jug[jug.competicion == "Mundial 2022"][["jugador", "equipo", "goles", "xg"]]
unir_fuentes(sb_wc, externa)
""")

md("""
## Módulo 4 · Extracción sin bloqueos
`ClienteHTTP` junta todas las técnicas: User-Agent rotativo, `Referer`, `Accept-Language`, pausas aleatorias,
reintentos con **backoff exponencial** ante 403/429/5xx, respeto de `Retry-After`, logging a archivo y **caché en disco**.
""")
code("""
import time
cli = ClienteHTTP(cache_dir="cache/demo", pausa=(0.5, 1.0))
url = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/competitions.json"

t0 = time.time(); cli.get_json(url); t1 = time.time(); cli.get_json(url); t2 = time.time()
print(f"Primera vez (red): {t1 - t0:.2f}s · Segunda vez (caché): {t2 - t1:.4f}s")
""")
code("""
# Un error no reintentable (404) se registra en el log y se maneja con try/except
try:
    cli.get_json("https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/999999999.json")
except Exception as e:
    print("Capturado:", type(e).__name__)

print(open("data/errores_extraccion.log", encoding="utf-8").read().splitlines()[-1])
""")

md("""
## Módulo 5 · Modelo de expected goals (xG)

Entrenamos con **~39.000 tiros** de cinco ligas y evaluamos en **3.520 tiros** de Mundial 2022, Copa América 2024 y Euro 2024
(partidos que el modelo nunca vio). El script `scripts/02_entrenar.py` hace el entrenamiento; acá vemos el proceso.

### Variables: distancia y ángulo
""")
code("""
from futbol import xg as X

t = tiros[tiros.tipo_tiro != "Penalty"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, col, cortes in [(axes[0], "distancia", np.arange(0, 42, 2)), (axes[1], "angulo", np.linspace(0, 1.6, 17))]:
    g = t.groupby(pd.cut(t[col], cortes), observed=True).gol.agg(["mean", "size"])
    g = g[g["size"] > 30]
    ax.bar([i.mid for i in g.index], g["mean"], width=(cortes[1] - cortes[0]) * 0.9, color="#3d8bff")
    ax.set_xlabel(col); ax.set_ylabel("% de gol"); ax.set_title(f"Probabilidad de gol según {col}")
plt.tight_layout()
""")
md("### Del modelo de reglas al machine learning")
code("""
import json
m = json.load(open("data/metricas.json", encoding="utf-8"))
pd.DataFrame(m["global"]).T
""")
md("""
- **Reglas del curso** (0,6 / 0,3 / 0,05): predice más del doble de los goles reales.
- **Logística con distancia y ángulo**: ya queda bien calibrada.
- **Modelo propio** (logística con splines + gradient boosting, con contexto, pase previo y freeze frame): casi igual al xG profesional de StatsBomb.
""")
code("""
from futbol.visual import calibracion_plot
curvas = {k: pd.DataFrame(v) for k, v in m["calibracion"].items()}
calibracion_plot(curvas);
""")
code("""
imp = pd.DataFrame(m["importancia"]).set_index("variable")
imp.importancia.head(10).sort_values().plot.barh(figsize=(7, 4), color="#2ecc71", title="Importancia por permutación");
""")
md("### Calculadora: el mismo lugar, distinto contexto")
code("""
modelo = X.ModeloXG.cargar("modelos/modelo_xg.joblib")
casos = {
    "Desde el punto penal, con el pie": X.tiro_manual(108, 40),
    "Mismo lugar, de cabeza tras centro": X.tiro_manual(108, 40, parte_cuerpo="Head", tipo_pase="centro", altura_pase="High Pass"),
    "Mismo lugar, 3 rivales tapando": X.tiro_manual(108, 40, rivales_cono=3, rivales_cerca=1, bajo_presion=1),
    "Mano a mano tras pase filtrado": X.tiro_manual(108, 40, mano_a_mano=1, tipo_pase="filtrado", rivales_cono=0, arquero_dist=6),
    "Desde 25 metros": X.tiro_manual(95, 40),
}
pd.Series({k: float(modelo.predict(v)[0]) for k, v in casos.items()}, name="xG").round(3)
""")

md("## Módulo 6 · matplotlib y mplsoccer")
code("""
from futbol import visual as V

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, len(arg) + 1), arg.xg_favor, marker="o", label="xG a favor", color="#3d8bff")
ax.plot(range(1, len(arg) + 1), arg.goles_favor, marker="s", ls="--", label="Goles", color="#2ecc71")
ax.plot(range(1, len(arg) + 1), arg.xg_media_movil_3, label="Media móvil 3 partidos", color="#f5a623")
ax.set_xticks(range(1, len(arg) + 1), arg.rival, rotation=45, ha="right")
ax.set_title("Argentina: xG por partido (Mundial 2022 y Copa América 2024)"); ax.legend(); plt.tight_layout()
""")
code("""
eq = pd.read_parquet("data/equipos_torneo.parquet")
V.dispersion_equipos(eq[eq.competicion == "Mundial 2022"]);
""")
code("""
tiros_test = tiros[tiros.rol == "test"]
V.mapa_tiros(tiros_test[(tiros_test.equipo == "Argentina") & (tiros_test.competicion == "Mundial 2022")],
             titulo="Argentina · Mundial 2022 (tamaño = xG)");
""")
code("""
V.densidad_tiros(tiros_test[tiros_test.competicion == "Euro 2024"], titulo="Desde dónde se remató en la Euro 2024");
""")
code("""
nodos = pd.read_parquet("data/red_nodos.parquet"); aristas = pd.read_parquet("data/red_aristas.parquet")
n = nodos[(nodos.match_id == final.match_id) & (nodos.equipo == "Argentina")]
a = aristas[(aristas.match_id == final.match_id) & (aristas.equipo == "Argentina")]
V.red_pases(n, a, titulo="Red de pases de Argentina en la final (hasta el primer cambio)");
""")

md("## Módulo 7 · Radar, percentiles, xG flow y mapas de calor")
code("""
tf = tiros_test[tiros_test.match_id == final.match_id]
V.xg_flow(tf, "Argentina", "France", titulo="Final del Mundial 2022: xG acumulado");
""")
code("""
params = ["npxG/90", "xA/90", "Pases clave/90", "Pases progresivos/90", "Regates/90", "Toques/90"]
cols = ["npxg_p90", "xa_p90", "pases_clave_p90", "pases_progresivos_p90", "regates_ok_p90", "toques_p90"]
wc = jug[(jug.competicion == "Mundial 2022") & (jug.minutos >= 180)]
del_ = wc[wc.grupo == "Delantero"]
lo = [float(del_[c].quantile(0.05)) for c in cols]; hi = [float(del_[c].quantile(0.95)) for c in cols]
messi = wc[wc.jugador.str.contains("Messi")].iloc[0]; mbappe = wc[wc.jugador.str.contains("Mbappé")].iloc[0]
V.radar_comparativo(params, messi[cols].tolist(), mbappe[cols].tolist(), lo, hi, "Messi", "Mbappé");
""")
code("""
pc = ["npxg_p90", "tiros_p90", "xa_p90", "pases_clave_p90", "pases_al_area_p90", "pases_progresivos_p90",
      "conducciones_progresivas_p90", "regates_ok_p90", "pct_pases", "recuperaciones_p90", "presiones_p90", "quites_ok_p90"]
nombres = ["npxG", "Tiros", "xA", "Pases\\nclave", "Pases al\\nárea", "Pases\\nprogresivos", "Conducciones\\nprogresivas",
           "Regates", "% pases", "Recupe-\\nraciones", "Presiones", "Quites"]
V.pizza_percentiles(nombres, [messi[f"pctl_{c}"] for c in pc], None, "Lionel Messi · Mundial 2022",
                    "Percentil contra delanteros de los 3 torneos (180+ minutos, cada 90)");
""")
code("""
toques = pd.read_parquet("data/toques_torneo.parquet")
V.mapa_calor(toques[(toques.competicion == "Mundial 2022") & toques.jugador.str.contains("Messi")],
             titulo="Messi en el Mundial 2022: dónde tocó la pelota");
""")
code("""
V.goles_vs_xg(jug.groupby("apodo")[["tiros", "goles", "xg"]].sum().query("tiros >= 8").reset_index());
""")

md("""
## Módulo 8 · Dashboard en Streamlit

La app está en `app/app.py` y usa las mismas funciones. Para correrla:

```bash
streamlit run app/app.py
```

Para publicarla gratis: subí el proyecto a GitHub, entrá a [share.streamlit.io](https://share.streamlit.io),
conectá el repo y elegí `app/app.py`. Tiene cinco secciones: **Partido** (xG flow, mapa de tiros y red de pases),
**Equipos**, **Jugadores** (ranking, radar, pizza y mapa de calor), **Calculadora de xG** y **Modelo**.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                  "colab": {"provenance": []}}
nbf.write(nb, "notebooks/analista_futbol.ipynb")
print("ok", len(C), "celdas")
