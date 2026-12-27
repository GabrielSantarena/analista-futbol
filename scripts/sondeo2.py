"""Sondeo temporal: estadisticas y lesionados (API-Football, plan gratis)."""
import os, json, time, requests
H = {"x-apisports-key": os.environ["API_FOOTBALL_KEY"]}
B = "https://v3.football.api-sports.io"
def get(ruta, **p):
    time.sleep(6.5)
    r = requests.get(B + ruta, headers=H, params=p, timeout=30)
    return r.json(), r.headers.get("x-ratelimit-requests-remaining")
def nota(t, x): print(f"::notice title={t}::" + (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, separators=(",", ":")))[:3500])
def eq(t):
    l, u = t.get("league") or {}, t.get("last_5") or {}
    g = lambda k: {c: ((l.get("goals") or {}).get(k) or {}).get("total", {}).get(c) for c in ("home", "away")}
    return {"n": t["name"], "PJ": (l.get("fixtures") or {}).get("played"), "G": (l.get("fixtures") or {}).get("wins"), "E": (l.get("fixtures") or {}).get("draws"),
            "gf": g("for"), "gc": g("against"), "forma": (l.get("form") or "")[-8:], "ult5": {"forma": u.get("form"), "gf": (u.get("goals") or {}).get("for", {}).get("total"), "gc": (u.get("goals") or {}).get("against", {}).get("total")}}
q = None
for i in (1661422, 1661423, 1661425, 1661424, 1629946, 1648308):
    d, q = get("/predictions", fixture=i)
    r = (d.get("response") or [None])[0]
    if not r: nota("P", {"id": i, "err": d.get("errors")}); continue
    nota("P", {"id": i, "pct": r["predictions"]["percent"], "consejo": r["predictions"]["advice"], "l": eq(r["teams"]["home"]), "v": eq(r["teams"]["away"]),
               "comp": {k: v for k, v in r["comparison"].items()}, "h2h": [f"{x['teams']['home']['name']} {x['goals']['home']}-{x['goals']['away']} {x['teams']['away']['name']} {x['fixture']['date'][:10]}" for x in r.get("h2h", [])[:5]]})
d, q = get("/injuries", date="2026-12-27")
R = d.get("response", [])
ids = {1661422, 1661423, 1661425, 1661424, 1629946, 1648308}
ligas = {}
for x in R: ligas[x["league"]["name"]] = ligas.get(x["league"]["name"], 0) + 1
nota("L", {"n": len(R), "err": d.get("errors"), "ligas": ligas, "mios": [[x["team"]["name"], x["player"]["name"], x["player"]["type"], x["player"]["reason"]] for x in R if x["fixture"]["id"] in ids]})
d, q = get("/injuries", league=39, season=2023)
nota("H", {"n": len(d.get("response", [])), "err": d.get("errors"), "quedan": q})
