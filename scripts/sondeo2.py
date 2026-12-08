"""Sondeo temporal: minuto de rojas y goles de los partidos con expulsados (ESPN)."""
import io, json, sys, importlib.util
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

spec = importlib.util.spec_from_file_location("espn", "scripts/07_espn.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)

d = pd.read_csv("data/espn.csv")
d = d[(d.rojas_local.fillna(0) + d.rojas_visitante.fillna(0)) > 0]


def uno(r):
    j = E.get(f"{E.B}/{E.LIGAS[r.codigo]}/summary", event=int(r.id))
    if not j:
        return {"id": int(r.id), "ok": False}
    comps = j.get("header", {}).get("competitions", [{}])[0].get("competitors", [])
    local = next((str(c.get("team", {}).get("id", c.get("id"))) for c in comps if c.get("homeAway") == "home"), None)
    ev = []
    for k in j.get("keyEvents", []):
        t = k.get("type", {})
        tipo = t.get("type") or t.get("text", "")
        if k.get("scoringPlay") or "red" in tipo.lower() or "red" in t.get("text", "").lower():
            ev.append({"tipo": tipo, "gol": bool(k.get("scoringPlay")), "t": k.get("period", {}).get("number"),
                       "min": k.get("clock", {}).get("displayValue"), "local": str(k.get("team", {}).get("id")) == local})
    return {"id": int(r.id), "ok": True, "n": len(j.get("keyEvents", [])), "ev": ev}


with ThreadPoolExecutor(max_workers=6) as ex:
    res = list(ex.map(uno, d.itertuples()))
with open("sondeo_rojas.jsonl", "w") as f:
    f.writelines(json.dumps(x, separators=(",", ":")) + "\n" for x in res)
print(f"::notice title=Sondeo::{len(res)} partidos, {sum(x['ok'] for x in res)} respondieron, {sum(bool(x.get('ev')) for x in res)} con eventos")
