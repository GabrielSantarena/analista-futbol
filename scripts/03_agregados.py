"""Paso 3: tablas de análisis por jugador, equipo y partido (groupby, pivot, por 90, percentiles).

Uso:  python scripts/03_agregados.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol import features as F  # noqa: E402
from futbol.limpieza import optimizar_tipos, percentil  # noqa: E402

D = Path("data")
tiros = pd.read_parquet(D / "tiros_xg.parquet")
partidos = pd.read_parquet(D / "partidos.parquet")
jp = pd.read_parquet(D / "jugadores_partido.parquet")
_num = jp.select_dtypes("number").columns
jp[_num] = jp[_num].fillna(0)
t = tiros[tiros.rol == "test"].copy()

# --- partidos: xG de cada lado ------------------------------------------------
xg_eq = t.groupby(["match_id", "equipo"]).xg.sum()
pt = partidos[partidos.rol == "test"].copy()
pt["xg_local"] = [xg_eq.get((m, e), 0.0) for m, e in zip(pt.match_id, pt.local)]
pt["xg_visitante"] = [xg_eq.get((m, e), 0.0) for m, e in zip(pt.match_id, pt.visitante)]
pt = pt.sort_values(["competicion", "fecha"])
pt.to_parquet(D / "partidos_xg.parquet", index=False)

# --- equipos -------------------------------------------------------------------
filas = []
for _, p in pt.iterrows():
    for eq, rival, gf, gc, xf, xc in [(p.local, p.visitante, p.goles_local, p.goles_visitante, p.xg_local, p.xg_visitante),
                                       (p.visitante, p.local, p.goles_visitante, p.goles_local, p.xg_visitante, p.xg_local)]:
        filas.append({"competicion": p.competicion, "match_id": p.match_id, "fecha": p.fecha, "equipo": eq, "rival": rival,
                      "goles_favor": gf, "goles_contra": gc, "xg_favor": xf, "xg_contra": xc})
ep = pd.DataFrame(filas)
# Nota: goles del resultado incluyen alargue; no incluyen tanda de penales
ep.to_parquet(D / "equipos_partido.parquet", index=False)
eq = ep.groupby(["competicion", "equipo"]).agg(
    partidos=("match_id", "nunique"), goles_favor=("goles_favor", "sum"), goles_contra=("goles_contra", "sum"),
    xg_favor=("xg_favor", "sum"), xg_contra=("xg_contra", "sum")).reset_index()
eq["xg_favor_pp"] = eq.xg_favor / eq.partidos
eq["xg_contra_pp"] = eq.xg_contra / eq.partidos
eq["xg_dif_pp"] = eq.xg_favor_pp - eq.xg_contra_pp
eq.to_parquet(D / "equipos_torneo.parquet", index=False)

# --- jugadores -----------------------------------------------------------------
GRUPO = {"Goalkeeper": "Arquero"}
for p in ["Back", "Center Back", "Wing Back"]:
    GRUPO.update({k: "Defensor" for k in jp.posicion.dropna().unique() if p in k})
for k in jp.posicion.dropna().unique():
    if k in GRUPO:
        continue
    if "Forward" in k or "Striker" in k or "Wing" in k:
        GRUPO[k] = "Delantero"
    elif "Midfield" in k:
        GRUPO[k] = "Mediocampista"

acciones = [c for c in jp.columns if c not in ("match_id", "competicion", "jugador", "equipo", "minutos", "posicion", "titular")]
ag = jp.groupby(["competicion", "jugador", "equipo"]).agg(
    partidos=("match_id", "nunique"), titular=("titular", "sum"), minutos=("minutos", "sum"),
    posicion=("posicion", lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
    **{c: (c, "sum") for c in acciones}).reset_index()
ag["grupo"] = ag.posicion.map(GRUPO).fillna("Mediocampista")

tj = t.groupby(["competicion", "jugador", "equipo"]).agg(
    tiros=("gol", "size"), goles=("gol", "sum"), xg=("xg", "sum"),
    npg=("gol", lambda g: g[~t.loc[g.index, "tipo_tiro"].eq("Penalty")].sum()),
    npxg=("xg", lambda g: g[~t.loc[g.index, "tipo_tiro"].eq("Penalty")].sum()),
    al_arco=("resultado", lambda r: r.isin(["Goal", "Saved", "Saved to Post"]).sum())).reset_index()
xa = t.dropna(subset=["asistidor"]).groupby(["competicion", "asistidor", "equipo"]).xg.sum().rename("xa").reset_index() \
    .rename(columns={"asistidor": "jugador"})
j = ag.merge(tj, on=["competicion", "jugador", "equipo"], how="left").merge(xa, on=["competicion", "jugador", "equipo"], how="left")
num = ["tiros", "goles", "xg", "npg", "npxg", "al_arco", "xa"]
j[num] = j[num].fillna(0)
j["pct_pases"] = np.where(j.pases > 0, 100 * j.pases_ok / j.pases, np.nan)
j["pct_regates"] = np.where(j.regates > 0, 100 * j.regates_ok / j.regates, np.nan)
j["xg_por_tiro"] = np.where(j.tiros > 0, j.xg / j.tiros, np.nan)
j["goles_menos_xg"] = j.goles - j.xg
P90 = ["tiros", "goles", "npg", "xg", "npxg", "xa", "asistencias", "pases_clave", "pases_progresivos", "pases_al_area",
       "conducciones_progresivas", "regates_ok", "quites_ok", "intercepciones", "recuperaciones", "presiones", "toques"]
j = F.por_90(j, P90)

# Percentiles dentro del mismo grupo de posición (todos los torneos juntos), con 180+ minutos
elegibles = j.minutos >= 180
for c in [f"{x}_p90" for x in P90] + ["pct_pases"]:
    j.loc[elegibles, f"pctl_{c}"] = j[elegibles].groupby("grupo")[c].transform(percentil)
j = optimizar_tipos(j.round(4), max_categorias=50)
j.to_parquet(D / "jugadores_torneo.parquet", index=False)

# --- toques por jugador y torneo ----------------------------------------------
to = pd.read_parquet(D / "toques.parquet").groupby(["competicion", "jugador", "equipo", "i", "j"]).n.sum().reset_index()
to.to_parquet(D / "toques_torneo.parquet", index=False)

print("partidos", len(pt), "| equipos", len(eq), "| jugadores", len(j), "| con 180+ min", int(elegibles.sum()))
print(j[j.competicion == "Mundial 2022"].nlargest(5, "xg")[["jugador", "minutos", "goles", "xg", "xa", "npxg_p90"]].to_string())

# --- apodos (nombre corto) desde las alineaciones en caché -----------------------
from futbol.extraccion import ClienteHTTP, StatsBomb  # noqa: E402

sb = StatsBomb(ClienteHTTP(cache_dir="cache/statsbomb", pausa=None))
apodos = {}
for mid in pt.match_id:
    for eq_ in sb.alineaciones(int(mid)):
        for jj in eq_["lineup"]:
            apodos[jj["player_name"]] = jj.get("player_nickname") or jj["player_name"]
ap = pd.DataFrame({"jugador": list(apodos), "apodo": list(apodos.values())})
ap.to_parquet(D / "apodos.parquet", index=False)
for nombre in ["jugadores_torneo", "red_nodos", "toques_torneo"]:
    df_ = pd.read_parquet(D / f"{nombre}.parquet")
    df_ = df_.drop(columns=["apodo"], errors="ignore").merge(ap, on="jugador", how="left")
    df_["apodo"] = df_["apodo"].fillna(df_["jugador"]).astype(str)
    df_.to_parquet(D / f"{nombre}.parquet", index=False)
tx = pd.read_parquet(D / "tiros_xg.parquet").drop(columns=["apodo"], errors="ignore").merge(ap, on="jugador", how="left")
tx["apodo"] = tx["apodo"].fillna(tx["jugador"])
tx.to_parquet(D / "tiros_xg.parquet", index=False)
print("apodos:", len(ap), ap.sample(5, random_state=1).to_dict("records"))
