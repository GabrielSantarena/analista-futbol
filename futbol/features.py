"""Del evento crudo de StatsBomb a tablas de análisis.

- tiros_de_partido: cada tiro con geometría, contexto, pase previo y freeze frame (módulo 5).
- minutos_jugados: minutos por jugador a partir de las alineaciones.
- acciones_de_partido: pases, pases progresivos, regates, quites, etc. por jugador.
- red_de_pases: posiciones medias y combinaciones del 11 inicial (módulos 6-7).
- toques_grilla: dónde toca la pelota cada jugador (para mapas de calor).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ARCO_X, ARCO_Y, POSTE_1, POSTE_2 = 120.0, 40.0, 36.0, 44.0


def distancia_angulo(x, y):
    """Distancia al centro del arco y ángulo de visión entre los postes (radianes)."""
    dist = math.hypot(ARCO_X - x, ARCO_Y - y)
    ang = abs(math.atan2(POSTE_2 - y, ARCO_X - x) - math.atan2(POSTE_1 - y, ARCO_X - x))
    return dist, ang


def _en_triangulo(px, py, x, y):
    def s(ax, ay, bx, by, cx, cy):
        return (ax - cx) * (by - cy) - (bx - cx) * (ay - cy)
    d1, d2, d3 = s(px, py, x, y, ARCO_X, POSTE_1), s(px, py, ARCO_X, POSTE_1, ARCO_X, POSTE_2), s(px, py, ARCO_X, POSTE_2, x, y)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))


def _min(t: str | None) -> float | None:
    if not t:
        return None
    m, s = t.split(":")
    return int(m) + int(s) / 60


def tiros_de_partido(eventos: list[dict], info: dict | None = None) -> list[dict]:
    """Tiros de un partido (sin tanda de penales) con todas las variables del modelo."""
    info = info or {}
    por_id = {e["id"]: e for e in eventos}
    filas = []
    for e in eventos:
        if e["type"]["name"] != "Shot" or e["period"] == 5:
            continue
        s = e["shot"]
        x, y = e["location"][:2]
        dist, ang = distancia_angulo(x, y)
        tipo_pase, altura_pase, asistidor = "ninguno", "ninguno", None
        kp = s.get("key_pass_id")
        if kp and kp in por_id:
            pe = por_id[kp]
            p = pe.get("pass", {})
            asistidor = pe.get("player", {}).get("name")
            if p.get("cross"):
                tipo_pase = "centro"
            elif p.get("through_ball") or p.get("technique", {}).get("name") == "Through Ball":
                tipo_pase = "filtrado"
            elif p.get("cut_back"):
                tipo_pase = "cutback"
            else:
                tipo_pase = "otro"
            altura_pase = p.get("height", {}).get("name", "ninguno")
        cono = cerca = 0
        arq_dist = arq_linea = None
        for j in s.get("freeze_frame") or []:
            if j.get("teammate"):
                continue
            jx, jy = j["location"]
            if j.get("position", {}).get("name") == "Goalkeeper":
                arq_dist = math.hypot(ARCO_X - jx, ARCO_Y - jy)
                arq_linea = int(_en_triangulo(jx, jy, x, y))
                continue
            cono += _en_triangulo(jx, jy, x, y)
            cerca += math.hypot(jx - x, jy - y) < 3
        filas.append({
            **info,
            "periodo": e["period"], "minuto": e["minute"], "segundo": e["second"],
            "equipo": e["team"]["name"], "jugador": e["player"]["name"], "asistidor": asistidor,
            "x": x, "y": y, "distancia": dist, "angulo": ang,
            "parte_cuerpo": s.get("body_part", {}).get("name"), "tecnica": s.get("technique", {}).get("name"),
            "tipo_tiro": s.get("type", {}).get("name"), "patron_juego": e.get("play_pattern", {}).get("name"),
            "primer_toque": int(bool(s.get("first_time"))), "bajo_presion": int(bool(e.get("under_pressure"))),
            "mano_a_mano": int(bool(s.get("one_on_one"))), "tras_regate": int(bool(s.get("follows_dribble"))),
            "tipo_pase": tipo_pase, "altura_pase": altura_pase,
            "rivales_cono": cono, "rivales_cerca": cerca, "arquero_dist": arq_dist, "arquero_en_linea": arq_linea,
            "end_x": (s.get("end_location") or [None, None])[0], "end_y": (s.get("end_location") or [None, None])[1],
            "resultado": s.get("outcome", {}).get("name"),
            "gol": int(s.get("outcome", {}).get("name") == "Goal"),
            "xg_statsbomb": s.get("statsbomb_xg"),
        })
    return filas


def minutos_jugados(alineaciones: list[dict], eventos: list[dict]) -> list[dict]:
    """Minutos por jugador usando los tramos de posición de la alineación."""
    fin = max((e["minute"] + e["second"] / 60 for e in eventos if e["period"] <= 4), default=90)
    filas = []
    for eq in alineaciones:
        for j in eq["lineup"]:
            pos = j.get("positions") or []
            if not pos:
                continue
            desde = min(_min(p.get("from")) or 0 for p in pos)
            hasta = max((_min(p.get("to")) if p.get("to") else fin) for p in pos)
            filas.append({"equipo": eq["team_name"], "jugador": j["player_name"],
                          "posicion": pos[0]["position"], "titular": int(pos[0].get("start_reason") == "Starting XI"),
                          "minutos": max(0.0, min(hasta, fin) - desde)})
    return filas


def _progresivo(x0, y0, x1, y1):
    d0 = math.hypot(ARCO_X - x0, ARCO_Y - y0)
    d1 = math.hypot(ARCO_X - x1, ARCO_Y - y1)
    return x1 > x0 and d1 <= 0.75 * d0 and x0 >= 40


def acciones_de_partido(eventos: list[dict]) -> list[dict]:
    """Conteos por jugador: pases, progresivos, al área, pases clave, regates, defensa, toques."""
    c = defaultdict(Counter)
    equipo_de = {}
    for e in eventos:
        if "player" not in e or e["period"] == 5:
            continue
        j = e["player"]["name"]
        equipo_de[j] = e["team"]["name"]
        t = e["type"]["name"]
        k = c[j]
        if e.get("location"):
            k["toques"] += 1
        if t == "Pass":
            p = e["pass"]
            if p.get("type", {}).get("name") in ("Throw-in", "Kick Off"):
                continue
            k["pases"] += 1
            ok = "outcome" not in p
            k["pases_ok"] += ok
            if p.get("shot_assist") or p.get("goal_assist"):
                k["pases_clave"] += 1
            if p.get("goal_assist"):
                k["asistencias"] += 1
            if ok:
                x0, y0 = e["location"]
                x1, y1 = p["end_location"]
                if _progresivo(x0, y0, x1, y1):
                    k["pases_progresivos"] += 1
                if x1 >= 102 and 18 <= y1 <= 62 and not (x0 >= 102 and 18 <= y0 <= 62):
                    k["pases_al_area"] += 1
                if p.get("cross"):
                    k["centros_ok"] += 1
        elif t == "Carry":
            x0, y0 = e["location"]
            x1, y1 = e["carry"]["end_location"]
            if _progresivo(x0, y0, x1, y1):
                k["conducciones_progresivas"] += 1
        elif t == "Dribble":
            k["regates"] += 1
            k["regates_ok"] += e["dribble"].get("outcome", {}).get("name") == "Complete"
        elif t == "Duel" and e.get("duel", {}).get("type", {}).get("name") == "Tackle":
            k["quites"] += 1
            k["quites_ok"] += e["duel"].get("outcome", {}).get("name") in ("Won", "Success", "Success In Play", "Success Out")
        elif t == "Interception":
            k["intercepciones"] += 1
        elif t == "Ball Recovery":
            k["recuperaciones"] += 1
        elif t == "Pressure":
            k["presiones"] += 1
        elif t == "Clearance":
            k["despejes"] += 1
        elif t == "Block":
            k["bloqueos"] += 1
    return [{"jugador": j, "equipo": equipo_de[j], **dict(v)} for j, v in c.items()]


def red_de_pases(eventos: list[dict], alineaciones: list[dict], min_pases: int = 3) -> tuple[list, list]:
    """Red de pases del 11 inicial hasta la primera sustitución de cada equipo.

    Devuelve (nodos, aristas): nodos con posición media y pases dados,
    aristas con cantidad de pases entre cada par (en ambos sentidos).
    """
    titulares = {}
    for eq in alineaciones:
        for j in eq["lineup"]:
            pos = j.get("positions") or []
            if pos and pos[0].get("start_reason") == "Starting XI":
                titulares[j["player_name"]] = (eq["team_name"], j.get("jersey_number"))
    primera_sub = defaultdict(lambda: 999.0)
    for e in eventos:
        if e["type"]["name"] == "Substitution":
            t = e["team"]["name"]
            primera_sub[t] = min(primera_sub[t], e["minute"] + e["second"] / 60)

    pos = defaultdict(list)
    pares = Counter()
    for e in eventos:
        if e["type"]["name"] != "Pass" or e["period"] > 2 or "outcome" in e["pass"]:
            continue
        eq = e["team"]["name"]
        if e["minute"] + e["second"] / 60 >= primera_sub[eq]:
            continue
        a, b = e["player"]["name"], e["pass"].get("recipient", {}).get("name")
        if a not in titulares or b not in titulares:
            continue
        pos[a].append(e["location"])
        pos[b].append(e["pass"]["end_location"])
        pares[(eq, *sorted((a, b)))] += 1

    nodos = []
    for j, locs in pos.items():
        arr = np.array(locs)
        eq, dorsal = titulares[j]
        nodos.append({"equipo": eq, "jugador": j, "dorsal": dorsal, "x": float(arr[:, 0].mean()),
                      "y": float(arr[:, 1].mean()), "participaciones": len(locs)})
    aristas = [{"equipo": eq, "a": a, "b": b, "pases": n} for (eq, a, b), n in pares.items() if n >= min_pases]
    return nodos, aristas


def toques_grilla(eventos: list[dict], nx: int = 12, ny: int = 8) -> list[dict]:
    """Cuenta toques de cada jugador en una grilla de nx × ny (cancha 120×80)."""
    g = defaultdict(Counter)
    eq_de = {}
    for e in eventos:
        if "player" not in e or not e.get("location") or e["period"] == 5:
            continue
        x, y = e["location"][:2]
        i = min(int(x / 120 * nx), nx - 1)
        j = min(int(y / 80 * ny), ny - 1)
        g[e["player"]["name"]][(i, j)] += 1
        eq_de[e["player"]["name"]] = e["team"]["name"]
    return [{"jugador": p, "equipo": eq_de[p], "i": i, "j": j, "n": n}
            for p, cnt in g.items() for (i, j), n in cnt.items()]


def por_90(df: pd.DataFrame, columnas: list[str], col_min: str = "minutos") -> pd.DataFrame:
    """Agrega columnas '<col>_p90' (valor cada 90 minutos)."""
    df = df.copy()
    for c in columnas:
        df[f"{c}_p90"] = np.where(df[col_min] > 0, df[c] / df[col_min] * 90, np.nan)
    return df
