"""Lista de partidos de cualquier liga o copa para armar la boleta (API-Football, plan gratis).

Guarda en otros.json los partidos de ayer, hoy y mañana. No gasta consultas: reutiliza la lista que ya bajó
06_recolectar_api.py. Las cuotas, estadísticas y bajas las pide la página solo cuando el usuario toca "Traer datos".
Los resultados se van sumando a resultados.csv; con 5 partidos o más de cada equipo dan estadísticas sin pedir nada.

Uso: API_FOOTBALL_KEY=... python scripts/09_otros_partidos.py --dir data/apifootball
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol.referencia import prob_estadisticas  # noqa: E402

BASE = "https://v3.football.api-sports.io"
TZ = "America/Argentina/Buenos_Aires"
TERMINADO = {"FT", "AET", "PEN"}
AFUERA = re.compile(r"\bU-?(1[5-9]|2[0-3])\b|\bW$|\bWomen|Femenin|Feminin|Youth|Primavera|Reserve|Juvenil|\bII$|\bIII$", re.I)
RESERVA = int(os.environ.get("RESERVA", 35))  # consultas que quedan libres para pedir los partidos de la boleta desde la página


class Sin(Exception):
    """Se acabaron las consultas del día."""


class Api:
    def __init__(self, key, pausa=6.5):
        self.s = requests.Session()
        self.s.headers["x-apisports-key"] = key
        self.quedan, self.usadas, self.pausa = None, 0, pausa

    def get(self, ruta, **params):
        if self.quedan is not None and self.quedan <= RESERVA:
            raise Sin
        time.sleep(self.pausa)
        r = self.s.get(BASE + ruta, params=params, timeout=40)
        r.raise_for_status()
        self.usadas += 1
        if r.headers.get("x-ratelimit-requests-remaining", "").isdigit():
            self.quedan = int(r.headers["x-ratelimit-requests-remaining"])
        j = r.json()
        if j.get("errors"):
            if "requests" in j["errors"]:
                raise Sin
            raise RuntimeError(f"{ruta} {params}: {j['errors']}")
        return j


def nuevo_partido(f):
    ini = datetime.fromisoformat(f["fixture"]["date"]).astimezone(ZoneInfo(TZ))
    r = {"id": f["fixture"]["id"], "liga": f["league"]["name"], "pais": f["league"]["country"], "lid": f["league"]["id"],
         "local": f["teams"]["home"]["name"], "visitante": f["teams"]["away"]["name"], "inicio": ini.strftime("%Y-%m-%dT%H:%M")}
    ft = (f.get("score") or {}).get("fulltime") or {}
    if f["fixture"]["status"]["short"] in TERMINADO and ft.get("home") is not None:
        r["g"] = [ft["home"], ft["away"]]  # a los 90 minutos: es lo que vale para 1X2
    elif f["fixture"]["status"]["short"] in {"PST", "CANC", "ABD", "AWD", "WO"}:
        r["sus"] = 1
    return r


def historial(archivo, P):
    """Suma los terminados a resultados.csv y devuelve los totales por (liga, equipo) de los últimos 300 días."""
    filas = {}
    if archivo.exists():
        with open(archivo, encoding="utf-8", newline="") as fh:
            filas = {int(r["id"]): r for r in csv.DictReader(fh)}
    for p in P.values():
        if "g" in p:
            filas[p["id"]] = {"id": p["id"], "fecha": p["inicio"][:10], "lid": p["lid"], "local": p["local"], "visitante": p["visitante"], "gl": p["g"][0], "gv": p["g"][1]}
    orden = sorted(filas.values(), key=lambda r: (r["fecha"], int(r["id"])))
    with open(archivo, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, ["id", "fecha", "lid", "local", "visitante", "gl", "gv"])
        w.writeheader()
        w.writerows(orden)
    desde, tot = str(datetime.now(ZoneInfo(TZ)).date() - timedelta(days=300)), {}
    for r in orden:
        if r["fecha"] < desde:
            continue
        gl, gv = int(r["gl"]), int(r["gv"])
        for eq, a, b in ((r["local"], gl, gv), (r["visitante"], gv, gl)):
            x = tot.setdefault((int(r["lid"]), eq), {"t": [0, 0, 0], "f": ""})
            x["t"] = [x["t"][0] + 1, x["t"][1] + a, x["t"][2] + b]
            x["f"] += "G" if a > b else "E" if a == b else "P"
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/apifootball")
    a = ap.parse_args()
    key = os.environ.get("API_FOOTBALL_KEY") or sys.exit("Falta API_FOOTBALL_KEY")
    d = Path(a.dir)
    archivo = d / "otros.json"
    ahora = datetime.now(ZoneInfo(TZ))
    hoy = ahora.date()
    P = {p["id"]: p for p in json.loads(archivo.read_text(encoding="utf-8"))["partidos"]} if archivo.exists() else {}
    api = Api(key)
    try:
        # La lista de partidos ya la bajó 06_recolectar_api.py: no se vuelve a pedir
        crudo = d / "tmp" / "fixtures.json"
        if crudo.exists():
            fx = json.loads(crudo.read_text(encoding="utf-8"))
        else:
            fx = []
            for k in (-1, 0, 1):
                try:
                    fx += api.get("/fixtures", date=str(hoy + timedelta(days=k)), timezone=TZ)["response"]
                except RuntimeError as e:
                    print("salteo", k, e)
        for f in fx:
            if AFUERA.search(f["league"]["name"]) or AFUERA.search(f["teams"]["home"]["name"]) or AFUERA.search(f["teams"]["away"]["name"]):
                continue
            n = nuevo_partido(f)
            P[n["id"]] = {**P.get(n["id"], {}), **n}
        print(f"{len(fx)} partidos en la lista, {len(P)} guardados")
        propias = historial(d / "resultados.csv", P)
        for p in P.values():
            t = propias.get((p["lid"], p["local"])), propias.get((p["lid"], p["visitante"]))
            pr = all(t) and prob_estadisticas(t[0]["t"], t[1]["t"])
            if pr and not p.get("e") and "g" not in p:
                p["e"] = {"p": [round(x, 3) for x in pr], "pj": [t[0]["t"][0], t[1]["t"][0]], "f": [t[0]["f"][-5:], t[1]["f"][-5:]]}
    except Sin:
        print("no quedan consultas para hoy; guardo lo que hay")
    except requests.RequestException as e:
        print("corto:", e)
    desde = str(hoy - timedelta(days=10))
    todos = sorted((p for p in P.values() if p["inicio"][:10] >= desde), key=lambda p: (p["inicio"], p["id"]))
    archivo.write_text(json.dumps({"hecho": ahora.strftime("%Y-%m-%dT%H:%M"), "partidos": todos}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pv = [p for p in todos if p["inicio"] > ahora.strftime("%Y-%m-%dT%H:%M")]
    print(f"otros: {len(pv)} por jugar, {sum(bool(p.get('e')) for p in pv)} con estadísticas propias · consultas usadas {api.usadas}")


if __name__ == "__main__":
    main()
