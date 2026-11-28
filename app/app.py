"""Analista de fútbol — dashboard Streamlit (módulo 8).

Correr desde la carpeta del proyecto:
    streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from futbol import visual as V  # noqa: E402
from futbol import xg as X  # noqa: E402

st.set_page_config(page_title="Analista de fútbol", page_icon="⚽", layout="wide")
D = RAIZ / "data"


@st.cache_data
def cargar(nombre):
    return pd.read_parquet(D / f"{nombre}.parquet")


@st.cache_data
def metricas():
    return json.loads((D / "metricas.json").read_text(encoding="utf-8"))


@st.cache_resource
def modelo():
    return X.ModeloXG.cargar(RAIZ / "modelos" / "modelo_xg.joblib")


def mostrar(fig):
    st.pyplot(fig, width="stretch")
    V.plt.close(fig)


tiros = cargar("tiros_xg")
tiros = tiros[tiros.rol == "test"]
partidos = cargar("partidos_xg")
jug = cargar("jugadores_torneo")
COMPS = ["Mundial 2022", "Copa América 2024", "Euro 2024"]

st.sidebar.title("⚽ Analista de fútbol")
seccion = st.sidebar.radio("Sección", ["Ligas y prode", "Partido", "Equipos", "Jugadores", "Calculadora de xG", "El modelo"])
comp = st.sidebar.selectbox("Torneo", COMPS) if seccion in ("Partido", "Equipos", "Jugadores") else COMPS[0]
st.sidebar.caption("Datos: StatsBomb Open Data. xG: modelo propio (logística + gradient boosting).")

# ------------------------------------------------------------------ Ligas y prode
if seccion == "Ligas y prode":
    from futbol import ligas as L
    DL = D / "ligas"
    if not (DL / "partidos.parquet").exists():
        st.header("Ligas y prode")
        st.info("Todavía no bajaste las ligas. En la carpeta del proyecto corré:\n\n"
                "`python scripts/04_ligas.py`\n\ny volvé a abrir esta sección.")
        st.stop()
    lp = pd.read_parquet(DL / "partidos.parquet")
    pred = pd.read_parquet(DL / "predicciones.parquet") if (DL / "predicciones.parquet").exists() else pd.DataFrame()
    rk = pd.read_parquet(DL / "ranking.parquet")
    met = json.loads((DL / "metricas.json").read_text(encoding="utf-8"))
    nombres = {c: f"{L.EUROPA[c][1]} ({L.EUROPA[c][0]})" if c in L.EUROPA else L.NUEVAS.get(c, c) for c in lp.codigo.unique()}
    orden = sorted(nombres, key=lambda c: (c != "ARG", nombres[c]))
    cod = st.sidebar.selectbox("Liga", orden, format_func=nombres.get)
    p = lp[lp.codigo == cod]
    actual = p[p.temporada == p.temporada.max()]
    st.header(f"{nombres[cod]} · temporada {actual.temporada.iat[0]}")
    st.caption(f"Datos de football-data.co.uk actualizados al {met.get('actualizado')}. Último partido cargado: "
               f"{actual.fecha.max():%d/%m/%Y}.")
    tab_prode, tab_tabla, tab_fuerza, tab_equipo, tab_modelo = st.tabs(
        ["Próximos partidos", "Tabla", "Fuerza de los equipos", "Equipo", "¿Qué tan bien predice?"])

    with tab_prode:
        px = pred[pred.codigo == cod] if len(pred) else pred
        if not len(px):
            st.info("No hay próximos partidos publicados para esta liga todavía.")
        else:
            st.write("Probabilidades del modelo y del mercado (cuotas promedio sin margen). "
                     "**Consejo** = resultado más probable; **Doble** = la doble oportunidad más segura.")
            tabla = pd.DataFrame({
                "Fecha": px.fecha.dt.strftime("%d/%m"), "Local": px.local, "Visitante": px.visitante,
                "1": px.p_local, "X": px.p_empate, "2": px.p_visitante,
                "Mercado 1": px.get("mercado_local", np.nan), "Mercado X": px.get("mercado_empate", np.nan), "Mercado 2": px.get("mercado_visitante", np.nan),
                "Consejo": px["1x2"], "Doble": px.doble, "Confianza": px.confianza,
                "Marcador": px.marcador_probable, "+2,5 goles": px.p_over_25})
            pct = {c: st.column_config.NumberColumn(format="%.0f%%") for c in
                   ["1", "X", "2", "Mercado 1", "Mercado X", "Mercado 2", "+2,5 goles"]}
            for c in pct:
                tabla[c] = tabla[c] * 100
            st.dataframe(tabla, hide_index=True, width="stretch", column_config=pct)
            if px.equipo_nuevo.any():
                st.warning("Algún equipo no tiene partidos en la base (recién ascendido o nombre distinto): "
                           "su predicción usa un equipo promedio.")
            dif = px.assign(d=(px.p_local - px.get("mercado_local", px.p_local)).abs()).nlargest(3, "d")
            if "mercado_local" in px and dif.d.max() > 0.08:
                st.caption("Donde el modelo más se aleja del mercado: " + "; ".join(
                    f"{r.local}-{r.visitante} (modelo {r.p_local:.0%} vs mercado {r.mercado_local:.0%} para el local)"
                    for r in dif.itertuples()) + ". El mercado suele saber más (lesiones, rotaciones): usalo como alerta, no como certeza.")

    with tab_tabla:
        t = L.tabla_posiciones(actual)
        cols = ["pos", "equipo", "pj", "g", "e", "p", "gf", "gc", "dg", "pts", "forma"]
        if t.xgf.notna().any():
            cols += ["xgf", "xgc", "xg_dif_pp"]
        if t.tiros_f.notna().any():
            cols += ["tiros_f", "tiros_c"]
        st.dataframe(t[cols], hide_index=True, width="stretch", height=min(40 * len(t) + 40, 800),
                     column_config={"xgf": st.column_config.NumberColumn("xG a favor", format="%.1f"),
                                    "xgc": st.column_config.NumberColumn("xG en contra", format="%.1f"),
                                    "xg_dif_pp": st.column_config.NumberColumn("Dif. xG por partido", format="%+.2f"),
                                    "forma": st.column_config.TextColumn("Últimos 5")})
        if cod == "ARG":
            st.caption("Tabla anual de todos los partidos de la temporada (Apertura + Clausura juntos, sin playoffs separados).")

    with tab_fuerza:
        r = rk[rk.codigo == cod].sort_values("balance")
        r = r[r.equipo.isin(set(actual.local) | set(actual.visitante))]
        fig, ax = V.plt.subplots(figsize=(8, 0.32 * len(r) + 1))
        V._fig_oscura(fig, ax); V._ejes_oscuros(ax)
        ax.barh(r.equipo, r.ataque, color=V.VERDE, label="Goles esperados a favor")
        ax.barh(r.equipo, -r.defensa, color=V.ROJO, label="Goles esperados en contra")
        ax.axvline(0, color=V.LINEA)
        ax.set_xlabel("Por partido, contra un rival promedio en cancha neutral")
        ax.legend(facecolor=V.FONDO, labelcolor=V.TEXTO, loc="lower right")
        fig.tight_layout()
        mostrar(fig)
        st.caption("Calculado con el modelo: pesa más lo reciente y descuenta la dificultad de los rivales.")

    with tab_equipo:
        eq = st.selectbox("Equipo", sorted(set(actual.local) | set(actual.visitante)))
        h = L.historial_equipo(actual, eq)
        c = st.columns(4)
        c[0].metric("Puntos", int(h.pts.sum()), f"{h.pts.mean():.2f} por partido", delta_color="off")
        c[1].metric("Goles", f"{int(h.gf.sum())} - {int(h.gc.sum())}")
        c[2].metric("Local", f"{h[h.condicion == 'L'].pts.mean():.2f} pts/p")
        c[3].metric("Visitante", f"{h[h.condicion == 'V'].pts.mean():.2f} pts/p")
        from futbol.limpieza import media_movil
        fig, ax = V.plt.subplots(figsize=(10, 4))
        V._fig_oscura(fig, ax); V._ejes_oscuros(ax)
        x = range(len(h))
        hay_xg = h.xgf.notna().all()
        a_favor = h.xgf if hay_xg else h.gf
        en_contra = h.xgc if hay_xg else h.gc
        ax.plot(list(x), media_movil(a_favor.to_numpy(), 5), color=V.AZUL, lw=2.5, label=("xG" if hay_xg else "Goles") + " a favor (media 5)")
        ax.plot(list(x), media_movil(en_contra.to_numpy(), 5), color=V.ROSA, lw=2.5, label=("xG" if hay_xg else "Goles") + " en contra (media 5)")
        colores = {"G": V.VERDE, "E": V.AMARILLO, "P": V.ROJO}
        ax.scatter(list(x), [0] * len(h), c=[colores[r] for r in h.res], s=40, marker="s")
        ax.set_xticks(list(x), [f"{'vs' if c == 'L' else '@'} {r}" for c, r in zip(h.condicion, h.rival)], rotation=60, ha="right", fontsize=7)
        ax.legend(facecolor=V.FONDO, labelcolor=V.TEXTO)
        fig.tight_layout()
        mostrar(fig)
        st.dataframe(h[["fecha", "condicion", "rival", "gf", "gc", "res"] + (["xgf", "xgc"] if hay_xg else [])].iloc[::-1],
                     hide_index=True, width="stretch")

    with tab_modelo:
        m = met.get("backtest", {}).get(cod)
        if not m:
            st.info("Corré el script sin --sin-backtest para ver esta parte.")
        else:
            st.write(f"Simulación de la temporada: cada semana el modelo se entrenó solo con los partidos anteriores "
                     f"y predijo los de esa semana ({m['partidos']} partidos).")
            c = st.columns(3)
            c[0].metric("Acierto 1X2 del modelo", f"{m['acierto_1x2']:.0%}")
            if "acierto_1x2_mercado" in m:
                c[1].metric("Acierto 1X2 del favorito de las casas", f"{m['acierto_1x2_mercado']:.0%}")
            c[2].metric("Acierto con doble oportunidad", f"{m['acierto_doble']:.0%}")
            st.caption(f"Brier (más bajo es mejor): modelo {m['brier_modelo']:.3f}"
                       + (f" · mercado {m['brier_mercado']:.3f}" if "brier_mercado" in m else "")
                       + ". Si el mercado gana, conviene mezclar las dos fuentes y no confiar solo en el modelo.")

# ------------------------------------------------------------------ Partido
elif seccion == "Partido":
    p = partidos[partidos.competicion == comp].sort_values("fecha", ascending=False)
    etiquetas = {r.match_id: f"{r.fecha} · {r.local} {r.goles_local}-{r.goles_visitante} {r.visitante} ({r.etapa})"
                 for r in p.itertuples()}
    mid = st.selectbox("Partido", list(etiquetas), format_func=etiquetas.get)
    r = p[p.match_id == mid].iloc[0]
    t = tiros[tiros.match_id == mid]
    st.header(f"{r.local} {r.goles_local} - {r.goles_visitante} {r.visitante}")
    c = st.columns(4)
    c[0].metric(f"xG {r.local}", f"{r.xg_local:.2f}")
    c[1].metric(f"xG {r.visitante}", f"{r.xg_visitante:.2f}")
    c[2].metric(f"Tiros {r.local}", int((t.equipo == r.local).sum()))
    c[3].metric(f"Tiros {r.visitante}", int((t.equipo == r.visitante).sum()))
    mostrar(V.xg_flow(t, r.local, r.visitante, titulo="xG acumulado"))
    a, b = st.columns(2)
    with a:
        mostrar(V.mapa_tiros(t[t.equipo == r.local], titulo=r.local))
    with b:
        mostrar(V.mapa_tiros(t[t.equipo == r.visitante], titulo=r.visitante))
    st.subheader("Red de pases (11 inicial, hasta el primer cambio)")
    eq = st.radio("Equipo", [r.local, r.visitante], horizontal=True)
    nodos, aristas = cargar("red_nodos"), cargar("red_aristas")
    mostrar(V.red_pases(nodos[(nodos.match_id == mid) & (nodos.equipo == eq)],
                        aristas[(aristas.match_id == mid) & (aristas.equipo == eq)], titulo=eq))
    with st.expander("Todos los tiros del partido"):
        st.dataframe(t[["minuto", "equipo", "apodo", "parte_cuerpo", "tipo_tiro", "resultado", "xg", "xg_statsbomb"]]
                     .sort_values("minuto"), hide_index=True, width="stretch",
                     column_config={"xg": st.column_config.NumberColumn("xG propio", format="%.2f"),
                                    "xg_statsbomb": st.column_config.NumberColumn("xG StatsBomb", format="%.2f")})

# ------------------------------------------------------------------ Equipos
elif seccion == "Equipos":
    eq = cargar("equipos_torneo")
    eq = eq[eq.competicion == comp].sort_values("xg_dif_pp", ascending=False)
    st.header(f"Equipos · {comp}")
    st.caption("xG a favor y en contra por partido. Los goles incluyen alargue y no la tanda de penales.")
    st.dataframe(eq[["equipo", "partidos", "goles_favor", "goles_contra", "xg_favor", "xg_contra", "xg_favor_pp", "xg_contra_pp", "xg_dif_pp"]],
                 hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                ["xg_favor", "xg_contra", "xg_favor_pp", "xg_contra_pp", "xg_dif_pp"]})
    mostrar(V.dispersion_equipos(eq))
    equipo = st.selectbox("Ver partido a partido", list(eq.equipo))
    ep = cargar("equipos_partido")
    e = ep[(ep.competicion == comp) & (ep.equipo == equipo)].sort_values("fecha")
    from futbol.limpieza import media_movil
    fig, ax = V.plt.subplots(figsize=(10, 4))
    V._fig_oscura(fig, ax); V._ejes_oscuros(ax)
    x = range(len(e))
    ax.bar([i - 0.2 for i in x], e.xg_favor, width=0.4, color=V.AZUL, label="xG a favor")
    ax.bar([i + 0.2 for i in x], e.xg_contra, width=0.4, color=V.ROSA, label="xG en contra")
    ax.plot(list(x), e.goles_favor, "o", color=V.VERDE, label="Goles a favor", markersize=9)
    if len(e) >= 2:
        ax.plot(list(x), media_movil(e.xg_favor.to_numpy(), 3), color=V.AMARILLO, label="Media móvil xG (3)")
    ax.set_xticks(list(x), e.rival, rotation=30, ha="right")
    ax.legend(facecolor=V.FONDO, labelcolor=V.TEXTO)
    fig.tight_layout()
    mostrar(fig)

# ------------------------------------------------------------------ Jugadores
elif seccion == "Jugadores":
    st.header(f"Jugadores · {comp}")
    j = jug[jug.competicion == comp]
    c1, c2, c3 = st.columns(3)
    grupo = c1.selectbox("Posición", ["Todas", "Delantero", "Mediocampista", "Defensor", "Arquero"])
    min_min = c2.slider("Minutos mínimos", 0, 700, 180, 30)
    METRICAS = {"xG": "xg", "Goles": "goles", "Goles − xG": "goles_menos_xg", "xA": "xa", "npxG/90": "npxg_p90",
                "xA/90": "xa_p90", "Pases clave/90": "pases_clave_p90", "Pases progresivos/90": "pases_progresivos_p90",
                "Regates/90": "regates_ok_p90", "Recuperaciones/90": "recuperaciones_p90", "Quites/90": "quites_ok_p90"}
    orden = c3.selectbox("Ordenar por", list(METRICAS))
    f = j[(j.minutos >= min_min) & ((j.grupo == grupo) if grupo != "Todas" else True)].sort_values(METRICAS[orden], ascending=False)
    st.dataframe(f[["apodo", "equipo", "grupo", "minutos", "goles", "xg", "xa", "goles_menos_xg", "npxg_p90", "xa_p90",
                    "pases_clave_p90", "pases_progresivos_p90", "regates_ok_p90"]],
                 hide_index=True, width="stretch", height=320,
                 column_config={"apodo": st.column_config.TextColumn("Jugador"),
                                **{c: st.column_config.NumberColumn(format="%.2f") for c in
                                ["minutos", "xg", "xa", "goles_menos_xg", "npxg_p90", "xa_p90", "pases_clave_p90",
                                 "pases_progresivos_p90", "regates_ok_p90"]}})

    con_pctl = j[j.minutos >= 180]
    if len(con_pctl):
        st.subheader("Perfil del jugador")
        apodo_de = dict(zip(con_pctl.jugador, con_pctl.apodo))
        nombre = st.selectbox("Jugador (180+ minutos)", con_pctl.sort_values("xg", ascending=False).jugador.unique(),
                              format_func=lambda n: f"{apodo_de[n]} ({n})" if apodo_de[n] != n else n)
        fila = con_pctl[con_pctl.jugador == nombre].iloc[0]
        a, b = st.columns(2)
        with a:
            pc = ["npxg_p90", "tiros_p90", "xa_p90", "pases_clave_p90", "pases_al_area_p90", "pases_progresivos_p90",
                  "conducciones_progresivas_p90", "regates_ok_p90", "pct_pases", "recuperaciones_p90", "presiones_p90", "quites_ok_p90"]
            nombres = ["npxG", "Tiros", "xA", "Pases\nclave", "Pases al\nárea", "Pases\nprogresivos",
                       "Conducciones\nprogresivas", "Regates", "% pases", "Recupe-\nraciones", "Presiones", "Quites"]
            vals = [0 if pd.isna(fila[f"pctl_{c}"]) else fila[f"pctl_{c}"] for c in pc]
            mostrar(V.pizza_percentiles(nombres, vals, None, f"{fila.apodo} · {fila.equipo}",
                                        f"Percentil contra {fila.grupo.lower()}s de los 3 torneos (180+ min, cada 90)"))
        with b:
            to = cargar("toques_torneo")
            mostrar(V.mapa_calor(to[(to.competicion == comp) & (to.jugador == nombre)], titulo="Dónde tocó la pelota"))
            tj = tiros[(tiros.competicion == comp) & (tiros.jugador == nombre)]
            if len(tj):
                mostrar(V.mapa_tiros(tj, titulo=f"Tiros: {int(tj.gol.sum())} goles · {tj.xg.sum():.2f} xG"))

        st.subheader("Comparar con otro jugador")
        otro = st.selectbox("Segundo jugador", [n for n in con_pctl.jugador.unique() if n != nombre],
                            format_func=lambda n: apodo_de[n])
        fila2 = con_pctl[con_pctl.jugador == otro].iloc[0]
        params = ["npxG/90", "xA/90", "Pases clave/90", "Pases progr./90", "Regates/90", "Recuperac./90"]
        cols = ["npxg_p90", "xa_p90", "pases_clave_p90", "pases_progresivos_p90", "regates_ok_p90", "recuperaciones_p90"]
        ref = jug[jug.minutos >= 180]
        lo = [float(ref[c].quantile(0.05)) for c in cols]
        hi = [float(ref[c].quantile(0.95)) for c in cols]
        mostrar(V.radar_comparativo(params, fila[cols].tolist(), fila2[cols].tolist(), lo, hi,
                                    fila.apodo, fila2.apodo))

# ------------------------------------------------------------------ Calculadora
elif seccion == "Calculadora de xG":
    st.header("Calculadora de xG")
    st.write("Elegí desde dónde y cómo se remata. El modelo devuelve la probabilidad de gol.")
    a, b = st.columns(2)
    with a:
        dist_fondo = st.slider("Distancia a la línea de fondo (m aprox.)", 0.5, 40.0, 12.0, 0.5)
        lateral = st.slider("Posición lateral (0 = centro del arco)", -30.0, 30.0, 0.0, 0.5)
        parte = st.selectbox("Parte del cuerpo", ["Right Foot", "Left Foot", "Head"],
                             format_func={"Right Foot": "Pie derecho", "Left Foot": "Pie izquierdo", "Head": "Cabeza"}.get)
        tipo = st.selectbox("Tipo de tiro", ["Open Play", "Free Kick", "Penalty"],
                            format_func={"Open Play": "Jugada", "Free Kick": "Tiro libre directo", "Penalty": "Penal"}.get)
        tecnica = st.selectbox("Técnica", ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick"],
                               format_func={"Normal": "Normal", "Half Volley": "Media volea", "Volley": "Volea",
                                            "Lob": "Vaselina", "Overhead Kick": "Chilena"}.get)
        pase = st.selectbox("Pase previo", ["otro", "centro", "filtrado", "cutback", "ninguno"])
        rivales = st.slider("Rivales tapando el arco", 0, 6, 1)
        cerca = st.slider("Rivales a menos de 3 m", 0, 4, 0)
        mano = st.checkbox("Mano a mano con el arquero")
        primer = st.checkbox("De primera")
    x, y = 120 - dist_fondo, 40 + lateral
    distancia = float(np.hypot(120 - x, 40 - y))
    tiro = X.tiro_manual(x, y, parte_cuerpo=parte, tipo_tiro=tipo, tecnica=tecnica, tipo_pase=pase,
                         altura_pase="High Pass" if pase == "centro" else ("ninguno" if pase == "ninguno" else "Ground Pass"),
                         rivales_cono=rivales, rivales_cerca=cerca, bajo_presion=int(cerca > 0), mano_a_mano=int(mano),
                         primer_toque=int(primer), arquero_dist=max(distancia / 2, 2) if mano else 1.5)
    p = float(modelo().predict(tiro)[0])
    with b:
        st.metric("xG del tiro", f"{p:.2f}", help="Probabilidad estimada de gol")
        fake = pd.DataFrame({"x": [x], "y": [y], "gol": [0], "xg": [p], "parte_cuerpo": [parte]})
        mostrar(V.mapa_tiros(fake, titulo=f"{p:.0%} de probabilidad de gol"))

# ------------------------------------------------------------------ Modelo
else:
    m = metricas()
    st.header("Cómo rinde el modelo de xG")
    st.write(f"Entrenado con **{m['n_train']:,}** tiros de ligas europeas y evaluado en **{m['n_test']:,}** tiros "
             "de Mundial 2022, Copa América 2024 y Euro 2024, que el modelo nunca vio.")
    st.dataframe(pd.DataFrame(m["global"]).T, width="stretch")
    st.caption("Log loss y Brier: más bajo es mejor. AUC: más alto es mejor. xG total debería parecerse a los goles.")
    a, b = st.columns(2)
    with a:
        mostrar(V.calibracion_plot({k: pd.DataFrame(v) for k, v in m["calibracion"].items()}))
    with b:
        imp = pd.DataFrame(m["importancia"]).head(10).sort_values("importancia")
        fig, ax = V.plt.subplots(figsize=(6.5, 5.5))
        V._fig_oscura(fig, ax); V._ejes_oscuros(ax)
        ax.barh(imp.variable, imp.importancia, color=V.VERDE)
        ax.set_title("Importancia por permutación")
        fig.tight_layout()
        mostrar(fig)
