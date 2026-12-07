"""Sondeo temporal: qué ligas responden en el marcador de ESPN y si acepta un rango de fechas."""
from datetime import date, timedelta

import requests

S = {"E0": "eng.1", "E1": "eng.2", "E2": "eng.3", "E3": "eng.4", "EC": "eng.5", "SC0": "sco.1", "SC1": "sco.2", "SC2": "sco.3",
     "SC3": "sco.4", "SP1": "esp.1", "SP2": "esp.2", "I1": "ita.1", "I2": "ita.2", "D1": "ger.1", "D2": "ger.2", "F1": "fra.1",
     "F2": "fra.2", "N1": "ned.1", "P1": "por.1", "B1": "bel.1", "T1": "tur.1", "G1": "gre.1", "AUT": "aut.1", "SWZ": "sui.1",
     "NOR": "nor.1", "SWE": "swe.1", "DNK": "den.1", "FIN": "fin.1", "POL": "pol.1", "ROU": "rou.1", "IRL": "irl.1",
     "RUS": "rus.1", "JPN": "jpn.1", "CHN": "chn.1", "ARG": "arg.1", "BOL": "bol.1"}
rango = f"{date.today() - timedelta(days=7):%Y%m%d}-{date.today() + timedelta(days=7):%Y%m%d}"
mal, bien = [], []
for cod, liga in S.items():
    r = requests.get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/scoreboard", params={"dates": "20261205"}, timeout=30)
    n = len(r.json().get("events", [])) if r.status_code == 200 else None
    (bien if n else mal).append(f"{cod}={n if r.status_code == 200 else 'HTTP ' + str(r.status_code)}")
print(f"::notice title=Sondeo::fecha 20261205%0ACON PARTIDOS: {' '.join(bien)}%0ASIN: {' '.join(mal)}")

for extra in ({}, {"dates": "20261206-20261208"}):
    r = requests.get("https://site.api.espn.com/apis/site/v2/sports/soccer/arg.1/scoreboard", params=extra, timeout=30)
    print(f"::notice title=Sondeo::{extra}: HTTP {r.status_code} {[e['date'] for e in r.json().get('events', [])][:6] if r.ok else r.text[:100]}")
