"""Sondeo de API-Football: qué permite el plan (temporadas, cobertura por liga). Gasta ~15 consultas.
No imprime la clave."""
import json, os, sys, time
import requests

KEY = os.environ.get("API_FOOTBALL_KEY", "")
BASE = "https://v3.football.api-sports.io"
out = {"hay_clave": bool(KEY)}


def get(ruta, **params):
    r = requests.get(BASE + ruta, params=params, headers={"x-apisports-key": KEY}, timeout=30)
    time.sleep(7)  # 10 por minuto en el plan gratis
    try:
        j = r.json()
    except Exception:
        return {"http": r.status_code, "texto": r.text[:300]}
    return {"http": r.status_code, "restantes_hoy": r.headers.get("x-ratelimit-requests-remaining"), **j}


if not KEY:
    print(json.dumps(out)); sys.exit(0)

st = get("/status")
out["status"] = {"errors": st.get("errors"), "plan": (st.get("response") or {}).get("subscription"), "requests": (st.get("response") or {}).get("requests")}
LIGAS = {"ARG": 128, "BRA": 71, "MEX": 262, "CHL": 265, "COL": 239, "USA": 253, "E0": 39}
out["ligas"] = {}
for cod, lid in {"ARG": 128}.items():
    j = get("/leagues", id=lid)
    resp = (j.get("response") or [{}])[0]
    temps = resp.get("seasons") or []
    actual = next((s for s in temps if s.get("current")), temps[-1] if temps else {})
    out["ligas"][cod] = {"nombre": (resp.get("league") or {}).get("name"), "errors": j.get("errors"),
                         "temporada_actual": actual.get("year"), "inicio": actual.get("start"), "fin": actual.get("end"),
                         "cobertura": actual.get("coverage"), "ultimas_temporadas": [s.get("year") for s in temps[-4:]]}
arg = out["ligas"]["ARG"]
for anio in []:
    j = get("/fixtures", league=128, season=anio)
    fx = j.get("response") or []
    jugados = [f for f in fx if (f.get("fixture") or {}).get("status", {}).get("short") in ("FT", "AET", "PEN")]
    out[f"fixtures_ARG_{anio}"] = {"errors": j.get("errors"), "total": len(fx), "jugados": len(jugados),
                                   "ultimo": jugados[-1]["fixture"]["date"] if jugados else None}
    if jugados and "stats_ejemplo" not in out:
        fid = jugados[-1]["fixture"]["id"]
        s = get("/fixtures/statistics", fixture=fid)
        out["stats_ejemplo"] = {"anio": anio, "errors": s.get("errors"),
                                "tipos": [x["type"] for x in ((s.get("response") or [{}])[0].get("statistics") or [])]}
        l = get("/fixtures/lineups", fixture=fid)
        out["lineups_ejemplo"] = {"errors": l.get("errors"), "equipos": len(l.get("response") or []),
                                  "titulares": len(((l.get("response") or [{}])[0]).get("startXI") or [])}
        i = get("/injuries", league=128, season=anio)
        out["injuries_ejemplo"] = {"errors": i.get("errors"), "registros": len(i.get("response") or [])}
# ¿Se puede pedir por fecha (sin temporada)?
for ruta, params in [("/fixtures", {"date": "2026-11-29"}), ("/fixtures", {"live": "all"}), ("/fixtures", {"league": 128, "next": 5}),
                     ("/fixtures", {"league": 128, "last": 5})]:
    j = get(ruta, **params)
    r = j.get("response") or []
    out[f"{ruta} {params}"] = {"errors": j.get("errors"), "total": len(r),
                               "ejemplo": [f"{x['teams']['home']['name']} - {x['teams']['away']['name']} {x['fixture']['date'][:10]}" for x in r[:3]]}
    if params.get("date") and r:
        fid = r[0]["fixture"]["id"]
        s2 = get("/fixtures/statistics", fixture=fid)
        out["stats_por_id_actual"] = {"errors": s2.get("errors"), "equipos": len(s2.get("response") or [])}
        p2 = get("/predictions", fixture=fid)
        out["predictions_actual"] = {"errors": p2.get("errors"), "hay": bool(p2.get("response"))}
st = get("/status")
out["requests_final"] = (st.get("response") or {}).get("requests")
print(json.dumps(out, indent=1, ensure_ascii=False))
