"""Junta, día a día, córners, tarjetas y remates de las ligas de América desde API-Football.

El plan gratis solo deja pedir partidos de ayer, hoy y mañana, así que este script corre una vez por día
(lo lanza .github/workflows/recolectar.yml) y agrega los partidos terminados de ayer a un CSV que se guarda
en la rama "datos-api". Gasta 1 consulta por la lista del día + 1 por partido (unas 20-60 por día, de 100).

Uso: API_FOOTBALL_KEY=... python scripts/06_recolectar_api.py --archivo estadisticas.csv [--fecha 2026-12-01]
"""
import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE = "https://v3.football.api-sports.io"
LIGAS = {128: "ARG", 71: "BRA", 262: "MEX", 265: "CHL", 239: "COL", 253: "USA"}
# Para el árbitro (jugados y próximos) se miran también las ligas europeas
TODAS = {**LIGAS, 39: "E0", 40: "E1", 140: "SP1", 135: "I1", 78: "D1", 61: "F1", 88: "N1", 94: "P1"}
TERMINADO = {"FT", "AET", "PEN"}
CAMPOS = {"Corner Kicks": "corners", "Yellow Cards": "amarillas", "Red Cards": "rojas", "Total Shots": "tiros",
          "Shots on Goal": "al_arco", "expected_goals": "xg", "Ball Possession": "posesion", "Fouls": "faltas"}
TOPE = 90  # dejamos margen sobre las 100 diarias
RESERVA = 30  # y estas quedan libres para pedir los partidos de la boleta desde la página


class Api:
    def __init__(self, key):
        self.s = requests.Session()
        self.s.headers["x-apisports-key"] = key
        self.usadas, self.quedan = 0, None

    def get(self, ruta, esencial=False, **params):
        """esencial: no respeta la reserva (la lista de partidos del día, que la boleta necesita)."""
        if self.usadas >= TOPE or (not esencial and self.quedan is not None and self.quedan <= RESERVA):
            raise RuntimeError("tope diario alcanzado")
        for intento in range(3):
            r = self.s.get(BASE + ruta, params=params, timeout=30)
            self.usadas += 1
            if r.headers.get("x-ratelimit-requests-remaining", "").isdigit():
                self.quedan = int(r.headers["x-ratelimit-requests-remaining"])
            time.sleep(6.5)  # 10 por minuto
            if r.status_code == 200:
                j = r.json()
                if j.get("errors"):
                    raise RuntimeError(f"{ruta} {params}: {j['errors']}")
                return j.get("response") or []
            time.sleep(10 * (intento + 1))
        r.raise_for_status()


def numero(v):
    if v is None:
        return None
    if isinstance(v, str):
        v = v.replace("%", "").strip()
        try:
            return float(v)
        except ValueError:
            return None
    return float(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archivo", default="data/apifootball/estadisticas.csv")
    ap.add_argument("--fecha", help="AAAA-MM-DD (hora argentina). Por defecto, ayer.")
    a = ap.parse_args()
    key = os.environ.get("API_FOOTBALL_KEY")
    if not key:
        sys.exit("Falta API_FOOTBALL_KEY")
    hoy_ar = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).date()
    # Ayer y hoy (hora argentina): la ventana del plan gratis va por día UTC, así que alguno puede no estar
    # disponible según la hora; se salta sin cortar. De hoy solo entran los partidos ya terminados.
    fechas = [a.fecha] if a.fecha else [(hoy_ar + timedelta(days=d)).isoformat() for d in (-1, 0, 1)]
    previo = pd.read_csv(a.archivo) if os.path.exists(a.archivo) else pd.DataFrame(columns=["id"])
    ya = set(previo["id"].astype(int)) if len(previo) else set()

    api = Api(key)
    fx = []
    for fecha in fechas:
        try:
            fx += api.get("/fixtures", esencial=True, date=fecha, timezone="America/Argentina/Buenos_Aires")
        except RuntimeError as e:
            print("salteo", fecha, "->", e)
    # La lista cruda la reutiliza 09_otros_partidos.py (tmp/ no se guarda en la rama)
    tmp = os.path.join(os.path.dirname(os.path.abspath(a.archivo)), "tmp")
    os.makedirs(tmp, exist_ok=True)
    if fx and not a.fecha:
        with open(os.path.join(tmp, "fixtures.json"), "w", encoding="utf-8") as fh:
            json.dump(fx, fh)
    # Árbitros de todas nuestras ligas (jugados y próximos): historial por árbitro y árbitro del próximo partido
    arb = [{"id": f["fixture"]["id"], "codigo": TODAS[f["league"]["id"]], "fecha": f["fixture"]["date"][:10],
            "local": f["teams"]["home"]["name"], "visitante": f["teams"]["away"]["name"], "arbitro": f["fixture"].get("referee"),
            "estado": f["fixture"]["status"]["short"], "goles_local": f["goals"]["home"], "goles_visitante": f["goals"]["away"]}
           for f in fx if f["league"]["id"] in TODAS and f["fixture"].get("referee")]
    f_arb = os.path.join(os.path.dirname(os.path.abspath(a.archivo)), "arbitros.csv")
    if arb:
        viejo = pd.read_csv(f_arb) if os.path.exists(f_arb) else pd.DataFrame()
        pd.concat([viejo, pd.DataFrame(arb)], ignore_index=True).drop_duplicates("id", keep="last").to_csv(f_arb, index=False)
        print(f"árbitros: {len(arb)} partidos con árbitro")
    fx = [f for f in fx if f["league"]["id"] in LIGAS and f["fixture"]["status"]["short"] in TERMINADO and f["fixture"]["id"] not in ya]
    print(f"{', '.join(fechas)}: {len(fx)} partidos nuevos para bajar")
    filas = []
    for f in fx:
        try:
            st = api.get("/fixtures/statistics", fixture=f["fixture"]["id"])
        except RuntimeError as e:
            print("corto:", e)
            break
        if len(st) != 2:
            continue
        lados = {}
        for eq in st:
            lado = "local" if eq["team"]["id"] == f["teams"]["home"]["id"] else "visitante"
            for s in eq.get("statistics") or []:
                if s["type"] in CAMPOS:
                    lados[f"{CAMPOS[s['type']]}_{lado}"] = numero(s["value"])
        if lados.get("corners_local") is None:
            continue
        filas.append({"id": f["fixture"]["id"], "codigo": LIGAS[f["league"]["id"]], "fecha": f["fixture"]["date"][:10],
                      "local": f["teams"]["home"]["name"], "visitante": f["teams"]["away"]["name"],
                      "goles_local": f["goals"]["home"], "goles_visitante": f["goals"]["away"],
                      "ht_goles_local": ((f.get("score") or {}).get("halftime") or {}).get("home"),
                      "ht_goles_visitante": ((f.get("score") or {}).get("halftime") or {}).get("away"), **lados})
    nuevo = pd.concat([previo, pd.DataFrame(filas)], ignore_index=True) if filas else previo
    if len(nuevo):
        nuevo = nuevo.drop_duplicates("id", keep="last").sort_values(["fecha", "codigo"])
    os.makedirs(os.path.dirname(os.path.abspath(a.archivo)), exist_ok=True)
    nuevo.to_csv(a.archivo, index=False)
    print(f"guardados {len(filas)} partidos nuevos · total {len(nuevo)} · consultas usadas {api.usadas}")


if __name__ == "__main__":
    main()
