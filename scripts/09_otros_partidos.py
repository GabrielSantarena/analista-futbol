"""Partidos de cualquier liga o copa para armar la boleta (API-Football, plan gratis).

Guarda en otros.json los partidos de ayer, hoy y mañana con:
- cuotas: mediana de las casas (el plan gratis solo da las primeras 3 páginas: unos 30 partidos por día);
- estadísticas de la temporada de cada equipo: con los resultados que se van juntando en resultados.csv (gratis) y,
  si no alcanza, 1 consulta por partido, primero los que no tienen cuotas;
- bajas informadas. Solo se muestran: en 4.166 partidos de 2022-2025 contarlas no mejoró el acierto.
Se corre después de 06_recolectar_api.py y usa solo las consultas que sobran del día.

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
from statistics import median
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


def cuota_mediana(resp):
    """[1, X, 2] con la mediana de los porcentajes sin margen (aguanta una casa desactualizada) y cuántas casas."""
    ps, cs = [], []
    for b in resp.get("bookmakers", []):
        for m in b["bets"]:
            if m["id"] != 1:
                continue
            v = {x["value"]: float(x["odd"]) for x in m["values"]}
            c = [v.get("Home"), v.get("Draw"), v.get("Away")]
            if all(x and x > 1 for x in c):
                t = sum(1 / x for x in c)
                ps.append([1 / x / t for x in c])
                cs.append(c)
    if not ps:
        return None
    p = [median(x[i] for x in ps) for i in range(3)]
    return {"p": [round(x / sum(p), 3) for x in p], "c": [round(median(x[i] for x in cs), 2) for i in range(3)], "n": len(ps)}


def totales(eq):
    """[partidos, goles a favor, goles en contra] de la temporada en esa competencia."""
    lg = eq.get("league") or {}
    g = lg.get("goals") or {}
    tot = lambda k: (((g.get(k) or {}).get("total") or {}).get("total")) or 0
    return [((lg.get("fixtures") or {}).get("played") or {}).get("total") or 0, tot("for"), tot("against")]


def forma(eq):
    """Últimos 5, del más viejo al más nuevo: G, E o P."""
    f = ((eq.get("league") or {}).get("form") or "")[-5:]
    return "".join({"W": "G", "D": "E", "L": "P"}.get(x, "") for x in f)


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
        dias = [str(hoy + timedelta(days=k)) for k in ((0, 1) if ahora.hour < 18 else (1, 0))]
        por_venir = lambda: [p for p in P.values() if p["inicio"] > ahora.strftime("%Y-%m-%dT%H:%M") and not p.get("sus")]
        for dia in dias:  # bajas (1 consulta por día)
            try:
                inj = {}
                for x in api.get("/injuries", date=dia, timezone=TZ)["response"]:
                    p = P.get(x["fixture"]["id"])
                    if p:
                        lado = 0 if x["team"]["name"] == p["local"] else 1
                        j = x["player"]["name"] + (" (duda)" if x["player"]["type"] == "Questionable" else "")
                        lista = inj.setdefault(p["id"], [[], []])[lado]
                        if j not in lista:
                            lista.append(j)
                for i, b in inj.items():
                    P[i]["b"] = b
            except RuntimeError as e:
                print("bajas", dia, e)
        for dia in dias:  # cuotas (10 partidos por página)
            if not any(p["inicio"][:10] == dia for p in por_venir()):
                continue
            pag, total = 1, 1
            try:
                while pag <= min(total, 3):
                    j = api.get("/odds", date=dia, bet=1, page=pag, timezone=TZ)
                    total = (j.get("paging") or {}).get("total") or 1
                    for r in j["response"]:
                        q = cuota_mediana(r)
                        if q and r["fixture"]["id"] in P:
                            P[r["fixture"]["id"]]["q"] = q
                    pag += 1
            except RuntimeError as e:
                print("cuotas", dia, e)
        # Estadísticas: primero los sin cuotas de ligas donde otros partidos sí tienen, después el resto sin cuotas y al final los demás
        pv = por_venir()
        con = {p["lid"] for p in pv if p.get("q")}
        cola = sorted((p for p in pv if "e" not in p), key=lambda p: (bool(p.get("q")), p["lid"] not in con, p["inicio"]))
        for p in cola:
            try:
                r = api.get("/predictions", fixture=p["id"])["response"]
            except RuntimeError as e:
                print("estadísticas", p["id"], e)
                continue
            p["e"] = None  # ya pedido
            if r:
                h, v = r[0]["teams"]["home"], r[0]["teams"]["away"]
                pr = prob_estadisticas(totales(h), totales(v))
                if pr:
                    p["e"] = {"p": [round(x, 3) for x in pr], "pj": [totales(h)[0], totales(v)[0]], "f": [forma(h), forma(v)]}
    except Sin:
        print("no quedan consultas para hoy; guardo lo que hay")
    except requests.RequestException as e:
        print("corto:", e)
    desde = str(hoy - timedelta(days=10))
    todos = sorted((p for p in P.values() if p["inicio"][:10] >= desde), key=lambda p: (p["inicio"], p["id"]))
    archivo.write_text(json.dumps({"hecho": ahora.strftime("%Y-%m-%dT%H:%M"), "partidos": todos}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pv = por_venir()
    print(f"otros: {len(pv)} por jugar, {sum(bool(p.get('q')) for p in pv)} con cuotas, {sum(bool(p.get('e')) for p in pv)} con estadísticas, "
          f"{sum(not p.get('q') and not p.get('e') for p in pv)} sin nada · usadas {api.usadas}, quedan {api.quedan}")


if __name__ == "__main__":
    main()
