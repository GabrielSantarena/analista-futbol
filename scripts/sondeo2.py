"""Sondeo temporal: ESPN, ClubElo y árbitro de API-Football."""
import json, os, time, io
import requests
out = {}
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0"
def g(url, **kw):
    try:
        r = S.get(url, timeout=30, **kw); return r
    except Exception as e:
        return str(e)
# ESPN: rango de fechas y detalle de un partido
for liga in ["arg.1", "bra.1", "mex.1", "eng.1"]:
    r = g(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/scoreboard", params={"dates": "20260101-20261205", "limit": 1000})
    if isinstance(r, str): out[liga] = {"error": r}; continue
    j = r.json(); ev = j.get("events", [])
    jug = [e for e in ev if e.get("status", {}).get("type", {}).get("completed")]
    out[liga] = {"http": r.status_code, "eventos": len(ev), "terminados": len(jug), "primero": ev[0]["date"] if ev else None, "ultimo": ev[-1]["date"] if ev else None}
    if jug and liga in ("arg.1", "eng.1"):
        e = jug[-1]; s = g(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/summary", params={"event": e["id"]}).json()
        bt = s.get("boxscore", {}).get("teams", [])
        out[liga]["ejemplo"] = {"partido": e.get("name"), "stats": [[x.get("name") + "=" + str(x.get("displayValue")) for x in t.get("statistics", [])] for t in bt][:1],
                                "arbitro": [o.get("displayName") for o in s.get("gameInfo", {}).get("officials", [])],
                                "linescores": [c.get("linescores") for c in e["competitions"][0]["competitors"]]}
    time.sleep(1)
# temporadas pasadas ESPN
r = g("https://site.api.espn.com/apis/site/v2/sports/soccer/arg.1/scoreboard", params={"dates": "20250101-20251231", "limit": 1000})
out["arg_2025"] = len(r.json().get("events", [])) if not isinstance(r, str) else r
# ClubElo
r = g("http://api.clubelo.com/2026-12-01")
out["clubelo"] = {"http": getattr(r, "status_code", r), "inicio": r.text[:300] if not isinstance(r, str) else ""}
# Árbitro en API-Football
key = os.environ.get("API_FOOTBALL_KEY")
if key:
    r = S.get("https://v3.football.api-sports.io/fixtures", params={"date": time.strftime("%Y-%m-%d"), "league": 39, "season": 2026}, headers={"x-apisports-key": key}, timeout=30)
    j = r.json(); out["apif_arbitro"] = {"errors": j.get("errors"), "refs": [f["fixture"].get("referee") for f in j.get("response", [])][:5]}
    r = S.get("https://v3.football.api-sports.io/fixtures", params={"date": time.strftime("%Y-%m-%d")}, headers={"x-apisports-key": key}, timeout=30)
    j = r.json(); fx = j.get("response", [])
    out["apif_hoy"] = {"total": len(fx), "con_arbitro": sum(1 for f in fx if f["fixture"].get("referee")),
                       "ligas_nuestras": [(f["league"]["id"], f["fixture"].get("referee"), f["fixture"]["status"]["short"]) for f in fx if f["league"]["id"] in (39, 40, 140, 135, 78, 61, 88, 94, 128, 71, 262, 265, 239, 253)][:20]}
print(json.dumps(out, indent=1, ensure_ascii=False))
