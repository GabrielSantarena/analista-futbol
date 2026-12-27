"""Paso 5: genera dashboard.html, un solo archivo que se abre con doble clic (sin Python).

Por defecto incluye solo las ligas actuales y las predicciones del paso 4.
Con --con-torneos agrega Mundial 2022, Copa América 2024, Euro 2024, la calculadora y el modelo de xG.

Uso:
    python scripts/05_exportar_html.py                  # → dashboard.html (solo ligas)
    python scripts/05_exportar_html.py --con-torneos    # ligas + torneos terminados
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from futbol import xg as X  # noqa: E402

D = RAIZ / "data"


EXTRA_PARTIDO = ["corners_local", "corners_visitante", "amarillas_local", "amarillas_visitante", "rojas_local", "rojas_visitante",
                 "tiros_local", "tiros_visitante", "al_arco_local", "al_arco_visitante", "ht_goles_local", "ht_goles_visitante",
                 "faltas_local", "faltas_visitante"]


def col(df, cols, redondeo=None):
    """DataFrame → dict de listas (formato columnar, ocupa menos que una lista de objetos)."""
    out = {}
    for c in cols:
        s = df[c]
        if redondeo and c in redondeo:
            s = s.astype(float).round(redondeo[c])
        if pd.api.types.is_datetime64_any_dtype(s):
            s = s.dt.strftime("%Y-%m-%d")
        out[c] = [None if (isinstance(v, float) and math.isnan(v)) else (v.item() if hasattr(v, "item") else v)
                  for v in s.tolist()]
    return out


def torneos():
    tiros = pd.read_parquet(D / "tiros_xg.parquet")
    tiros = tiros[tiros.rol == "test"].copy()
    tiros["cabeza"] = tiros.parte_cuerpo.eq("Head").astype(int)
    tiros["penal"] = tiros.tipo_tiro.eq("Penalty").astype(int)
    partidos = pd.read_parquet(D / "partidos_xg.parquet")
    jug = pd.read_parquet(D / "jugadores_torneo.parquet")
    for c in jug.select_dtypes("category").columns:
        jug[c] = jug[c].astype(str)
    metricas = ["npxg_p90", "tiros_p90", "xa_p90", "pases_clave_p90", "pases_al_area_p90", "pases_progresivos_p90",
                "conducciones_progresivas_p90", "regates_ok_p90", "pct_pases", "recuperaciones_p90", "presiones_p90",
                "quites_ok_p90", "intercepciones_p90"]
    pctl = [f"pctl_{m}" for m in metricas]
    jug = jug[jug.minutos >= 1]
    for c in pctl:
        if c not in jug:
            jug[c] = np.nan
    base = ["competicion", "jugador", "apodo", "equipo", "grupo", "posicion", "partidos", "minutos", "tiros", "goles",
            "npg", "xg", "npxg", "xa", "asistencias", "goles_menos_xg"]
    r = {c: 3 for c in ["minutos", "xg", "npxg", "xa", "goles_menos_xg"] + metricas}
    r.update({c: 0 for c in pctl})

    # Toques: una grilla de 12x8 por jugador y torneo (solo 90+ minutos)
    to = pd.read_parquet(D / "toques_torneo.parquet")
    con_min = set(zip(jug[jug.minutos >= 90].competicion, jug[jug.minutos >= 90].jugador))
    toques = {}
    for (comp, j), g in to.groupby(["competicion", "jugador"]):
        if (comp, j) not in con_min:
            continue
        v = np.zeros(96, dtype=int)
        v[(g.i * 8 + g.j).to_numpy()] = g.n.to_numpy()
        toques[f"{comp}|{j}"] = v.tolist()

    # Redes de pases por partido y equipo
    nodos = pd.read_parquet(D / "red_nodos.parquet")
    aristas = pd.read_parquet(D / "red_aristas.parquet")
    redes = {}
    for (mid, eq), n in nodos.groupby(["match_id", "equipo"]):
        n = n.reset_index(drop=True)
        pos = {j: i for i, j in enumerate(n.jugador)}
        a = aristas[(aristas.match_id == mid) & (aristas.equipo == eq)]
        redes[f"{mid}|{eq}"] = {
            "n": [[r.apodo, None if pd.isna(r.dorsal) else int(r.dorsal), round(r.x, 1), round(r.y, 1), int(r.participaciones)]
                  for r in n.itertuples()],
            "a": [[pos[r.a], pos[r.b], int(r.pases)] for r in a.itertuples() if r.a in pos and r.b in pos]}

    eq_p = pd.read_parquet(D / "equipos_partido.parquet")
    eq_t = pd.read_parquet(D / "equipos_torneo.parquet")
    return {
        "partidos": col(partidos, ["match_id", "competicion", "fecha", "etapa", "local", "visitante", "goles_local",
                                   "goles_visitante", "xg_local", "xg_visitante"], {"xg_local": 2, "xg_visitante": 2}),
        "tiros": col(tiros, ["match_id", "competicion", "equipo", "apodo", "jugador", "minuto", "segundo", "x", "y", "xg",
                             "xg_statsbomb", "gol", "cabeza", "penal", "resultado"],
                     {"x": 1, "y": 1, "xg": 3, "xg_statsbomb": 3}),
        "jugadores": col(jug, base + metricas + pctl, r),
        "metricas_jugador": metricas,
        "toques": toques,
        "redes": redes,
        "equipos_partido": col(eq_p, ["competicion", "match_id", "fecha", "equipo", "rival", "goles_favor", "goles_contra",
                                      "xg_favor", "xg_contra"], {"xg_favor": 2, "xg_contra": 2}),
        "equipos_torneo": col(eq_t, ["competicion", "equipo", "partidos", "goles_favor", "goles_contra", "xg_favor",
                                     "xg_contra", "xg_favor_pp", "xg_contra_pp", "xg_dif_pp"],
                              {c: 2 for c in ["xg_favor", "xg_contra", "xg_favor_pp", "xg_contra_pp", "xg_dif_pp"]}),
    }


def calculadora():
    """Grilla de xG precalculada con el modelo: así la calculadora funciona sin Python."""
    modelo = X.ModeloXG.cargar(RAIZ / "modelos" / "modelo_xg.joblib")
    dist = np.arange(0.5, 40, 1.0)       # metros desde la línea de fondo
    lat = np.arange(-30, 31, 1.0)        # metros desde el centro del arco
    D_, L_ = np.meshgrid(dist, lat, indexing="ij")
    x, y = (120 - D_).ravel(), (40 + L_).ravel()
    distancia = np.hypot(120 - x, 40 - y)
    angulo = np.abs(np.arctan2(44 - y, 120 - x) - np.arctan2(36 - y, 120 - x))
    capas = {}
    for parte in ["pie", "cabeza"]:
        for riv in range(4):
            for mano in (0, 1):
                df = pd.DataFrame({
                    "distancia": distancia, "angulo": angulo,
                    "parte_cuerpo": "Head" if parte == "cabeza" else "Right Foot", "tecnica": "Normal",
                    "tipo_tiro": "Open Play", "patron_juego": "Regular Play",
                    "tipo_pase": "centro" if parte == "cabeza" else "otro",
                    "altura_pase": "High Pass" if parte == "cabeza" else "Ground Pass",
                    "primer_toque": 0, "bajo_presion": int(riv > 0 and not mano), "mano_a_mano": mano, "tras_regate": 0,
                    "rivales_cono": 0 if mano else riv, "rivales_cerca": 0 if mano else min(riv, 1),
                    "arquero_dist": np.maximum(distancia / 2, 2) if mano else 1.5, "arquero_en_linea": 1})
                capas[f"{parte}|{riv}|{mano}"] = np.round(modelo.predict(df) * 1000).astype(int).tolist()
    return {"dist": dist.tolist(), "lat": lat.tolist(), "capas": capas, "penal": round(modelo.tasa_penal, 3)}


def ligas():
    DL = D / "ligas"
    if not (DL / "partidos.parquet").exists():
        return None
    from futbol import ligas as L
    p = pd.read_parquet(DL / "partidos.parquet")
    out = {"nombres": {}, "partidos": {}, "pred": {}, "ranking": {}, "metricas": {}}
    met = json.loads((DL / "metricas.json").read_text(encoding="utf-8"))
    out["actualizado"] = met.get("actualizado")
    pred = pd.read_parquet(DL / "predicciones.parquet") if (DL / "predicciones.parquet").exists() else pd.DataFrame()
    bt = pd.read_parquet(DL / "backtest.parquet") if (DL / "backtest.parquet").exists() else pd.DataFrame()
    out["resultados"] = {}
    rk = pd.read_parquet(DL / "ranking.parquet")
    for cod, g in p.groupby("codigo"):
        actual = g[g.temporada == g.temporada.max()].sort_values("fecha")
        out["nombres"][cod] = f"{L.EUROPA[cod][1]} ({L.EUROPA[cod][0]})" if cod in L.EUROPA else L.NUEVAS.get(cod, cod)
        if cod in L.SOLO_ESPN:  # sin cuotas de casas: solo el modelo, más precaución
            out["nombres"][cod] = f"🔹 {out['nombres'][cod]}"
        out["partidos"][cod] = {"temporada": str(actual.temporada.iat[0]), **col(
            actual, ["fecha", "local", "visitante", "goles_local", "goles_visitante", "xg_local", "xg_visitante"]
            + [c for c in EXTRA_PARTIDO if c in actual and actual[c].notna().any()],
            {"xg_local": 2, "xg_visitante": 2})}
        if len(pred):
            pc = pred[pred.codigo == cod]
            if len(pc):
                for c in ["mercado_local", "mercado_empate", "mercado_visitante", "p_over_15", "p_over_35", "p_ambos_marcan",
                          "p_valla_local", "p_valla_visitante", "p_local_por_2", "p_visitante_por_2"]:
                    if c not in pc:
                        pc = pc.assign(**{c: np.nan})
                if "top_marcadores" not in pc:
                    pc = pc.assign(top_marcadores="")
                if "hora" not in pc:
                    pc = pc.assign(hora="", inicio=pc.fecha)
                pc = pc.assign(inicio=pd.to_datetime(pc.inicio).dt.strftime("%Y-%m-%dT%H:%M"), hora=pc.hora.fillna(""))
                out["pred"][cod] = col(pc, ["fecha", "hora", "inicio", "local", "visitante", "p_local", "p_empate", "p_visitante",
                                            "mercado_local", "mercado_empate", "mercado_visitante", "1x2", "doble",
                                            "confianza", "marcador_probable", "p_over_25", "equipo_nuevo",
                                            "p_over_15", "p_over_35", "p_ambos_marcan", "p_valla_local",
                                            "p_valla_visitante", "p_local_por_2", "p_visitante_por_2", "top_marcadores"],
                                       {c: 3 for c in ["p_local", "p_empate", "p_visitante", "mercado_local",
                                                       "mercado_empate", "mercado_visitante", "p_over_25", "p_over_15",
                                                       "p_over_35", "p_ambos_marcan", "p_valla_local", "p_valla_visitante",
                                                       "p_local_por_2", "p_visitante_por_2"]})
                extra = [c for c in pc.columns if c.startswith(("p_corners", "p_tarjetas", "p_tiros", "p_al_arco", "p_mas_corners", "corners_", "tarjetas_", "tiros_", "al_arco_",
                                                               "p_local_1", "p_local_2", "p_local_3", "p_visitante_1", "p_visitante_2", "p_visitante_3", "goles_esp_",
                                                               "p_dif_", "p_hcp_", "p_tot_", "p_1_", "p_2_", "p_1x_", "p_x2_", "p_ht", "p_gol_ambos",
                                                               "p_faltas", "faltas_", "cuota_", "arbitro"))
                         and not c.endswith("_sinarb")
                         and pc[c].notna().any()]
                if extra:
                    out["pred"][cod].update(col(pc, extra, {c: 3 for c in extra if c != "arbitro"}))
        r = rk[(rk.codigo == cod) & rk.equipo.isin(set(actual.local) | set(actual.visitante))]
        extra = [c for c in r.columns if c.endswith(("_favor", "_contra")) and r[c].notna().any()]
        out["ranking"][cod] = col(r, ["equipo", "ataque", "defensa", "balance", *extra], {"ataque": 2, "defensa": 2, "balance": 2, **{c: 2 for c in extra}})
        if cod in met.get("backtest", {}):
            m = dict(met["backtest"][cod])
            # Métricas del combinado (si el JSON viene de una versión vieja, se calculan acá)
            if "acierto_1x2_combinado" not in m and len(bt):
                m.update({k: v for k, v in L.evaluar_backtest(bt[bt.codigo == cod]).items() if "combinado" in k})
            out["metricas"][cod] = m
        # Resultados recientes: lo que predijo el modelo (sin ver el partido) y lo que pasó
        if len(bt):
            r = bt[bt.codigo == cod].copy()
            if len(r):
                r["fecha"] = pd.to_datetime(r.fecha)
                r = r[r.fecha >= r.fecha.max() - pd.Timedelta(days=13)]
                if "goles_local" not in r:
                    r = r.merge(actual[["fecha", "local", "visitante", "goles_local", "goles_visitante"]],
                                on=["fecha", "local", "visitante"], how="left")
                for c in ["mercado_local", "mercado_empate", "mercado_visitante"]:
                    if c not in r:
                        r[c] = np.nan
                out["resultados"][cod] = col(r.dropna(subset=["goles_local"]).sort_values("fecha"),
                    ["fecha", "local", "visitante", "goles_local", "goles_visitante", "resultado", "p_local", "p_empate",
                     "p_visitante", "mercado_local", "mercado_empate", "mercado_visitante"],
                    {c: 3 for c in ["p_local", "p_empate", "p_visitante", "mercado_local", "mercado_empate", "mercado_visitante"]})
    return out


def otros():
    """Partidos de otras ligas y copas (09_otros_partidos.py) para la boleta: terminados y por jugar."""
    f = D / "apifootball" / "otros.json"
    if not f.exists():
        return None
    try:
        o = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None
    ahora = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).strftime("%Y-%m-%dT%H:%M")
    return {"hecho": o["hecho"], "res": {p["id"]: p["g"] for p in o["partidos"] if "g" in p},
            "partidos": [{k: v for k, v in p.items() if k != "lid" and v is not None} for p in o["partidos"] if p["inicio"] > ahora and not p.get("sus")]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "dashboard.html"))
    ap.add_argument("--con-torneos", action="store_true", help="agrega los torneos terminados y el modelo de xG")
    args = ap.parse_args()
    ahora = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires"))
    datos = {"generado": str(ahora.date()), "hecho": ahora.strftime("%Y-%m-%dT%H:%M"), "ligas": ligas(), "otros": otros()}
    if args.con_torneos:
        datos.update({**torneos(), "calc": calculadora(), "modelo": json.loads((D / "metricas.json").read_text(encoding="utf-8"))})
    elif datos["ligas"] is None:
        sys.exit("No hay ligas descargadas. Primero corré:  python scripts/04_ligas.py")
    texto = json.dumps(datos, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    plantilla = (RAIZ / "app" / "plantilla.html").read_text(encoding="utf-8")
    html = plantilla.replace("/*__DATOS__*/null", texto)
    Path(args.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(args.salida).write_text(html, encoding="utf-8")
    n = len(datos["ligas"]["nombres"]) if datos["ligas"] else 0
    print(f"Listo: {args.salida} ({len(html) / 1e6:.1f} MB, {n} ligas)")


if __name__ == "__main__":
    main()
