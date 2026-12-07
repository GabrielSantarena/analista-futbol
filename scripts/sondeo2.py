"""Sondeo temporal: ¿la página puede pedirle a ESPN los marcadores en vivo desde el navegador (CORS)?"""
import requests

lineas = []
for liga in ("arg.1", "eng.1", "bol.1", "aus.1"):
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{liga}/scoreboard"
    r = requests.get(url, headers={"Origin": "https://gabrielsantarena.github.io"}, timeout=30)
    ev = r.json().get("events", []) if r.status_code == 200 else []
    estados = sorted({e["status"]["type"]["state"] for e in ev})
    lineas.append(f"{liga}: HTTP {r.status_code}, allow-origin={r.headers.get('access-control-allow-origin')}, "
                  f"partidos={len(ev)}, estados={estados}, reloj={[e['status'].get('displayClock') for e in ev[:3]]}")
print("::notice title=Sondeo::" + "%0A".join(lineas))
