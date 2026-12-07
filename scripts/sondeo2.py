"""Sondeo temporal: ¿Highlightly tiene Chequia y Corea del Sur? Gasta como mucho 10 consultas."""
import os
import time

import requests

B = "https://sports.highlightly.net/football"
S = requests.Session()
S.headers["x-rapidapi-key"] = os.environ["HIGHLIGHTLY_KEY"]
lineas = []


def get(ruta, **p):
    r = S.get(B + ruta, params=p, timeout=40)
    time.sleep(1)
    if r.status_code != 200:
        lineas.append(f"{ruta} {p}: HTTP {r.status_code}")
        return None
    return r.json()


def lista(j):
    return j.get("data", []) if isinstance(j, dict) else (j or [])


for paises in (["Czech-Republic", "Czech Republic", "Czechia"], ["South-Korea", "South Korea", "Korea Republic"]):
    for pais in paises:
        ls = lista(get("/leagues", countryName=pais))
        if ls:
            break
    lineas.append(f"{pais}: " + "; ".join(f"{x.get('name')} (id {x.get('id')})" for x in ls[:12]))
    liga = next((x for n in ("Czech Liga", "First League", "1. Liga", "K League 1") for x in ls if x.get("name") == n), None)
    if not liga:
        continue
    j = get("/matches", leagueId=liga["id"], season=2026, limit=100)
    ms = lista(j)
    fin = sorted((m for m in ms if "Finished" in str((m.get("state") or {}).get("description"))), key=lambda m: m["date"])
    total = (j or {}).get("pagination", {}).get("totalCount") if isinstance(j, dict) else None
    lineas.append(f"{liga['name']} 2026: {total} partidos; terminados en la primera página: {len(fin)}; último: {fin[-1]['date'][:10] if fin else '-'}")
    if fin:
        st = get(f"/statistics/{fin[-1]['id']}")
        nombres = [s.get("displayName") for eq in lista(st) for s in eq.get("statistics", [])]
        lineas.append(f"Estadísticas del último: {sorted(set(nombres))}")

print("::notice title=Sondeo::" + "%0A".join(lineas))
