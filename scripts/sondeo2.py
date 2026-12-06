"""Sondeo temporal 2: ESPN (formatos de fecha) y ClubElo."""
import json, time
import requests
out = {}
S = requests.Session(); S.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
def g(url, **kw):
    try:
        return S.get(url, timeout=40, **kw)
    except Exception as e:
        return str(e)[:200]
B = "https://site.api.espn.com/apis/site/v2/sports/soccer"
for nombre, params in [("dia", {"dates": "20261129"}), ("mes", {"dates": "20261101-20261130"}), ("mes_limit", {"dates": "20261101-20261130", "limit": 500}),
                       ("anio", {"dates": "2026"}), ("sin", {})]:
    r = g(f"{B}/arg.1/scoreboard", params=params)
    if isinstance(r, str): out[nombre] = r; continue
    try:
        j = r.json(); ev = j.get("events", [])
        out[nombre] = {"http": r.status_code, "eventos": len(ev), "fechas": [ev[0]["date"], ev[-1]["date"]] if ev else None, "txt": "" if ev else r.text[:200]}
        if ev and "ejemplo" not in out:
            e = ev[0]; s = g(f"{B}/arg.1/summary", params={"event": e["id"]}).json()
            out["ejemplo"] = {"partido": e.get("name"), "stats": [[x.get("name") + "=" + str(x.get("displayValue")) for x in t.get("statistics", [])] for t in s.get("boxscore", {}).get("teams", [])],
                              "arbitro": [o.get("displayName") for o in s.get("gameInfo", {}).get("officials", [])],
                              "linescores": [c.get("linescores") for c in e["competitions"][0]["competitors"]]}
    except Exception as ex:
        out[nombre] = {"http": r.status_code, "txt": r.text[:200]}
    time.sleep(1)
r = g(f"{B}/eng.1/scoreboard", params={"dates": "20250801-20250831"}); out["eng_2025"] = len(r.json().get("events", [])) if not isinstance(r, str) and r.status_code == 200 else getattr(r, "text", r)[:200]
for u in ["https://api.clubelo.com/2026-12-01", "http://api.clubelo.com/2026-12-01", "http://clubelo.com/API"]:
    r = g(u); out[u] = {"http": getattr(r, "status_code", r), "inicio": r.text[:200] if not isinstance(r, str) else ""}
print(json.dumps(out, indent=1, ensure_ascii=False))
