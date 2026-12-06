"""Sondeo temporal 3: Highlightly (qué permite el plan gratis)."""
import json, os, time
import requests
key = os.environ.get("HIGHLIGHTLY_KEY", "")
out = {"hay_clave": bool(key)}
S = requests.Session(); S.headers.update({"x-rapidapi-key": key})
B = "https://sports.highlightly.net/football"
def g(ruta, **p):
    try:
        r = S.get(B + ruta, params=p, timeout=40); time.sleep(1)
        try: j = r.json()
        except Exception: j = r.text[:300]
        return r.status_code, j, {k: v for k, v in r.headers.items() if "limit" in k.lower() or "remaining" in k.lower()}
    except Exception as e:
        return None, str(e)[:200], {}
c, j, h = g("/leagues", countryName="Argentina"); out["ligas_arg"] = {"http": c, "headers": h, "data": (j.get("data") if isinstance(j, dict) else j)}
lid = None
if isinstance(j, dict):
    for l in j.get("data", []):
        if "Liga Profesional" in l.get("name", "") or "Primera" in l.get("name", ""):
            lid = l["id"]; break
out["lid"] = lid
for fecha in ["2026-11-29", "2026-06-01", "2025-11-01"]:
    c, j, h = g("/matches", leagueId=lid, date=fecha, timezone="America/Argentina/Buenos_Aires") if lid else (None, None, {})
    d = j.get("data", []) if isinstance(j, dict) else []
    out[f"partidos_{fecha}"] = {"http": c, "n": len(d), "msg": None if d else (j if not isinstance(j, dict) else {k: v for k, v in j.items() if k != "data"}),
                                "ej": d[0] if d and fecha == "2026-11-29" else None}
    if d and "stats" not in out:
        mid = d[0]["id"]
        c2, j2, _ = g(f"/statistics/{mid}"); out["stats"] = {"http": c2, "data": j2 if not isinstance(j2, dict) else j2}
        c3, j3, _ = g(f"/matches/{mid}"); out["detalle"] = {"http": c3, "data": (j3[0] if isinstance(j3, list) and j3 else j3)}
c, j, h = g("/matches", date="2026-12-06", timezone="America/Argentina/Buenos_Aires", limit=5); out["hoy"] = {"http": c, "headers": h, "pag": j.get("pagination") if isinstance(j, dict) else j}
txt = json.dumps(out, indent=1, ensure_ascii=False)
print(txt[:60000])
