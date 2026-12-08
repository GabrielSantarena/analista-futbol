"""Sondeo temporal: ¿el marcador del día de ESPN (el que usa la página) informa las rojas?"""
import json, importlib.util
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

spec = importlib.util.spec_from_file_location("espn", "scripts/07_espn.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
d = pd.read_csv("data/espn.csv")
d = d[(d.rojas_local.fillna(0) + d.rojas_visitante.fillna(0)) > 0].sort_values("fecha")
d = d.groupby("codigo").tail(3)
total = con = 0
muestra = None
for r in d.itertuples():
    liga = E.LIGAS[r.codigo]
    s = E.get(f"{E.B}/{liga}/summary", event=int(r.id))
    cuando = s["header"]["competitions"][0]["date"]
    dia = datetime.fromisoformat(cuando.replace("Z", "+00:00")).astimezone(ZoneInfo("America/New_York")).strftime("%Y%m%d")
    j = E.get(f"{E.B}/{liga}/scoreboard", dates=dia) or {}
    for ev in j.get("events", []):
        if int(ev["id"]) == int(r.id):
            total += 1
            rojas = [x for x in ev["competitions"][0].get("details", []) if x.get("redCard")]
            if rojas:
                con += 1
                muestra = muestra or {"detalle": {k: rojas[0].get(k) for k in ("type", "clock", "team", "redCard")},
                                      "ids": [c.get("id") for c in ev["competitions"][0]["competitors"]]}
print(f"::notice title=Sondeo::{con} de {total} partidos con roja la informan en el marcador del día. Muestra: {json.dumps(muestra)}")
