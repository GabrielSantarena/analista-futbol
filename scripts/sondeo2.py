"""Sondeo temporal: partidos que faltan en la página (API-Football, plan gratis)."""
import os, json, time, unicodedata, requests
H = {"x-apisports-key": os.environ["API_FOOTBALL_KEY"]}
B = "https://v3.football.api-sports.io"
TZ = "America/Argentina/Buenos_Aires"
def get(ruta, **p):
    time.sleep(6.5)  # plan gratis: 10 por minuto
    r = requests.get(B + ruta, headers=H, params=p, timeout=30)
    return r.json(), r.headers.get("x-ratelimit-requests-remaining")
def sin(t): return unicodedata.normalize("NFD", t).encode("ascii", "ignore").decode().lower()
j, q = get("/fixtures", date="2026-12-27", timezone=TZ)
F = j.get("response", [])
print(f"::notice title=Total::{len(F)} partidos, quedan {q}, errores {j.get('errors')}")
CL = ["guerir", "marocain", "khemisset", "massira", "jeunesse", "nassr", "egnatia"]
for f in F:
    l, v = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
    if not any(c in sin(l + " " + v) for c in CL): continue
    if any(x in sin(l + v) for x in ("u19", "u21", "u23", "women", " w")) : pass
    out = {"p": f"{l} vs {v}", "liga": f["league"]["name"], "pais": f["league"]["country"], "hora": f["fixture"]["date"][11:16], "id": f["fixture"]["id"]}
    o, q = get("/odds", fixture=f["fixture"]["id"])
    c = {}
    for r in o.get("response", []):
        for b in r["bookmakers"]:
            for m in b["bets"]:
                if m["id"] == 1: c[b["name"]] = [x["odd"] for x in m["values"]]
    out["cuotas"] = c
    if not c:
        d, q = get("/predictions", fixture=f["fixture"]["id"])
        r = d.get("response") or []
        out["pred"] = r[0]["predictions"]["percent"] if r else d.get("errors")
    out["quedan"] = q
    print("::notice title=Partido::" + json.dumps(out, ensure_ascii=False)[:1500])
for d in ("2026-12-27", "2026-12-28", "2026-12-29", "2026-12-31"):
    o, q = get("/odds", date=d, bet=1, page=1, timezone=TZ)
    print(f"::notice title=Dia {d}::{o.get('paging')} n={len(o.get('response', []))} err={o.get('errors')} quedan={q}")
