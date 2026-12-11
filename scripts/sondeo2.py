"""Sondeo temporal: cuotas de API-Football (plan gratis)."""
import os, json, requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
H = {"x-apisports-key": os.environ["API_FOOTBALL_KEY"]}
B = "https://v3.football.api-sports.io"
def get(ruta, **p):
    r = requests.get(B + ruta, headers=H, params=p, timeout=30)
    return r.status_code, r.json(), r.headers.get("x-ratelimit-requests-remaining")
hoy = datetime.now(ZoneInfo("America/Argentina/Buenos_Aires")).date()
res = {}
for d in (hoy, hoy + timedelta(days=1)):
    s, j, rest = get("/odds", date=str(d), page=1)
    res[str(d)] = {"status": s, "errores": j.get("errors"), "paginas": j.get("paging"), "n": len(j.get("response", [])), "quedan": rest}
    if j.get("response") and "muestra" not in res:
        x = j["response"][0]
        res["muestra"] = {"update": x.get("update"), "fixture": x["fixture"].get("id"), "liga": x["league"]["name"],
                          "casas": [{"casa": b["name"], "mercados": [m["name"] for m in b["bets"]][:4]} for b in x["bookmakers"]]}
        s2, j2, _ = get("/odds", fixture=x["fixture"]["id"])
        res["por_partido"] = {"casas": sorted({b["name"] for r in j2.get("response", []) for b in r["bookmakers"]})}
        s3, j3, _ = get("/odds/mapping", page=1)
        res["mapping_n"] = len(j3.get("response", []))
print("::notice title=Sondeo::" + json.dumps(res, ensure_ascii=False)[:3500])
