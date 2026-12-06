"""xG, árbitro y estadísticas de las ligas de América desde Highlightly (plan gratis: 100 consultas por día).

Cada corrida: (1) mira los partidos de ayer y hoy, (2) arma la lista de una temporada que falte,
(3) baja el detalle (árbitro) y las estadísticas (xG, córners, tarjetas, faltas, remates) de los partidos
pendientes, primero los más nuevos, hasta gastar el cupo. Lo que queda sigue al otro día.

Uso: HIGHLIGHTLY_KEY=... python scripts/08_highlightly.py --dir data/apifootball
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

B = "https://sports.highlightly.net/football"
AR = ZoneInfo("America/Argentina/Buenos_Aires")
PAISES = {"ARG": ("Argentina", ["Liga Profesional Argentina"]), "BRA": ("Brazil", ["Serie A"]), "MEX": ("Mexico", ["Liga MX"]),
          "CHL": ("Chile", ["Primera División", "Primera Division"]), "COL": ("Colombia", ["Primera A"]),
          "USA": ("USA", ["Major League Soccer", "MLS"])}
TEMPORADAS = [2026, 2025]
STATS = {"Expected Goals": "xg", "Corners": "corners", "Yellow cards": "amarillas", "Red cards": "rojas", "Fouls": "faltas",
         "Shots on target": "al_arco", "Shots off target": "_fuera", "Blocked shots": "_bloq"}
TOPE = 95


class Api:
    def __init__(self, key):
        self.s = requests.Session()
        self.s.headers["x-rapidapi-key"] = key
        self.usadas = 0

    def get(self, ruta, **params):
        if self.usadas >= TOPE:
            raise RuntimeError("cupo")
        self.usadas += 1
        r = self.s.get(B + ruta, params=params, timeout=40)
        time.sleep(0.6)
        if r.status_code == 429:
            raise RuntimeError("cupo")
        r.raise_for_status()
        return r.json()


def lista(j):
    return j.get("data", []) if isinstance(j, dict) else (j or [])


def basico(m, cod):
    est = m.get("state", {}) or {}
    sc = ((est.get("score") or {}).get("current") or "")
    gl, gv = (sc.split(" - ") + [None, None])[:2] if " - " in sc else (None, None)
    return {"id": m["id"], "codigo": cod, "fecha": datetime.fromisoformat(m["date"].replace("Z", "+00:00")).astimezone(AR).date().isoformat(),
            "local": m["homeTeam"]["name"], "visitante": m["awayTeam"]["name"], "goles_local": gl, "goles_visitante": gv,
            "terminado": "Finished" in (est.get("description") or "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/apifootball")
    a = ap.parse_args()
    key = os.environ.get("HIGHLIGHTLY_KEY")
    if not key:
        print("Sin HIGHLIGHTLY_KEY: no hago nada"); return
    os.makedirs(a.dir, exist_ok=True)
    f_est, f_cola, f_datos = (os.path.join(a.dir, n) for n in ("hl_estado.json", "hl_cola.csv", "highlightly.csv"))
    estado = json.load(open(f_est)) if os.path.exists(f_est) else {"ligas": {}, "temporadas_listas": []}
    cola = pd.read_csv(f_cola) if os.path.exists(f_cola) else pd.DataFrame(columns=["id", "codigo", "fecha", "local", "visitante", "goles_local", "goles_visitante", "terminado"])
    datos = pd.read_csv(f_datos) if os.path.exists(f_datos) else pd.DataFrame(columns=["id"])
    api = Api(key)
    nuevos = []
    try:
        # 1) ids de las ligas (una sola vez)
        for cod, (pais, nombres) in PAISES.items():
            if cod not in estado["ligas"]:
                ls = lista(api.get("/leagues", countryName=pais))
                hit = next((l for n in nombres for l in ls if l.get("name") == n), None)
                estado["ligas"][cod] = hit["id"] if hit else None
        ids = {v: k for k, v in estado["ligas"].items() if v}
        # 2) partidos de ayer y hoy
        hoy = datetime.now(AR).date()
        for d in (hoy - timedelta(days=1), hoy):
            off = 0
            while True:
                j = api.get("/matches", date=d.isoformat(), timezone="America/Argentina/Buenos_Aires", limit=100, offset=off)
                for m in lista(j):
                    if m.get("league", {}).get("id") in ids:
                        nuevos.append(basico(m, ids[m["league"]["id"]]))
                tot = (j.get("pagination") or {}).get("totalCount", 0) if isinstance(j, dict) else 0
                off += 100
                if off >= tot:
                    break
        # 3) una temporada completa que falte (para el historial)
        for cod, lid in estado["ligas"].items():
            if not lid:
                continue
            faltan = [t for t in TEMPORADAS if f"{cod}-{t}" not in estado["temporadas_listas"]]
            if faltan:
                t, off = faltan[0], 0
                while True:
                    j = api.get("/matches", leagueId=lid, season=t, limit=100, offset=off)
                    nuevos += [basico(m, cod) for m in lista(j)]
                    tot = (j.get("pagination") or {}).get("totalCount", 0) if isinstance(j, dict) else 0
                    off += 100
                    if off >= tot:
                        break
                estado["temporadas_listas"].append(f"{cod}-{t}")
                break
    except RuntimeError:
        pass
    if nuevos:
        cola = pd.concat([cola, pd.DataFrame(nuevos)], ignore_index=True).drop_duplicates("id", keep="last")
    # 4) detalle + estadísticas de los terminados que falten, del más nuevo al más viejo (ARG primero en empate)
    hechos = set(datos["id"].astype(int)) if len(datos) else set()
    pend = cola[cola.terminado.astype(bool) & ~cola.id.astype(int).isin(hechos)].copy()
    pend["prio"] = (pend.codigo != "ARG").astype(int)
    pend = pend.sort_values(["fecha", "prio"], ascending=[False, True])
    filas = []
    for _, m in pend.iterrows():
        try:
            det = api.get(f"/matches/{int(m.id)}")
            det = det[0] if isinstance(det, list) and det else det
            st = det.get("statistics") if isinstance(det, dict) else None
            if not st:
                st = api.get(f"/statistics/{int(m.id)}")
        except RuntimeError:
            break
        except requests.RequestException:
            continue
        fila = {k: m[k] for k in ("id", "codigo", "fecha", "local", "visitante", "goles_local", "goles_visitante")}
        fila["arbitro"] = ((det or {}).get("referee") or {}).get("name") if isinstance(det, dict) else None
        for eq in lista(st) if isinstance(st, dict) else (st or []):
            lado = "local" if eq["team"]["name"] == m.local else "visitante"
            for s in eq.get("statistics", []):
                if s.get("displayName") in STATS:
                    fila[f"{STATS[s['displayName']]}_{lado}"] = s.get("value")
        for lado in ("local", "visitante"):
            partes = [fila.get(f"{x}_{lado}") for x in ("al_arco", "_fuera", "_bloq")]
            if all(v is not None for v in partes):
                fila[f"tiros_{lado}"] = sum(partes)
            fila.pop(f"_fuera_{lado}", None); fila.pop(f"_bloq_{lado}", None)
        filas.append(fila)
    if filas:
        datos = pd.concat([datos, pd.DataFrame(filas)], ignore_index=True).drop_duplicates("id", keep="last")
    datos.to_csv(f_datos, index=False)
    cola.to_csv(f_cola, index=False)
    json.dump(estado, open(f_est, "w"))
    faltan = int((cola.terminado.astype(bool) & ~cola.id.astype(int).isin(set(datos["id"].astype(int)) if len(datos) else set())).sum())
    print(f"Highlightly: {api.usadas} consultas · {len(filas)} partidos nuevos · total {len(datos)} · pendientes {faltan} · ligas {estado['ligas']}")


if __name__ == "__main__":
    main()
