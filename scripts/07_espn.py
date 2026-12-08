"""Historial de córners, tarjetas, faltas y remates de las ligas de América desde ESPN (gratis, sin clave).

Football-data.co.uk no trae estas estadísticas para Argentina, Brasil, México, Chile, Colombia y EE.UU.
ESPN las publica partido por partido. El script recorre día por día (desde 2025) y guarda lo que ya
revisó, así cada corrida sigue donde quedó la anterior; los últimos días se revisan siempre de nuevo.

Uso: python scripts/07_espn.py --dir data/apifootball [--minutos 40]
"""
import argparse
import os
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import requests

B = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LIGAS = {"ARG": "arg.1", "BRA": "bra.1", "MEX": "mex.1", "CHL": "chi.1", "COL": "col.1", "USA": "usa.1",
         "BOL": "bol.1", "PER": "per.1", "ECU": "ecu.1", "URU": "uru.1", "PAR": "par.1", "VEN": "ven.1", "CRC": "crc.1",
         "CZE": "cze.1", "KOR": "kor.1", "KSA": "ksa.1", "AUS": "aus.1"}
DESDE = date(2025, 1, 1)
REVISAR_DIAS = 4  # los últimos días se vuelven a mirar (partidos que terminaron después)
CAMPOS = {"wonCorners": "corners", "foulsCommitted": "faltas", "totalShots": "tiros", "shotsOnTarget": "al_arco",
          "yellowCards": "amarillas", "redCards": "rojas", "possessionPct": "posesion"}
AR = ZoneInfo("America/Argentina/Buenos_Aires")
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"


def get(url, **params):
    for intento in range(3):
        try:
            r = S.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 404):  # liga o fecha que ESPN no tiene: no tiene sentido reintentar
                return None
        except requests.RequestException:
            pass
        time.sleep(2 + 3 * intento)
    return None


def num(v):
    try:
        return float(str(v).replace("%", ""))
    except (TypeError, ValueError):
        return None


def stats_de(lista):
    return {CAMPOS[x["name"]]: num(x.get("displayValue", x.get("value"))) for x in (lista or []) if x.get("name") in CAMPOS}


def partido(cod, liga, ev):
    comp = ev["competitions"][0]
    if not comp.get("status", ev.get("status", {})).get("type", {}).get("completed"):
        return None
    lados = {c["homeAway"]: c for c in comp["competitors"]}
    if set(lados) != {"home", "away"}:
        return None
    fila = {"id": int(ev["id"]), "codigo": cod,
            "fecha": datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(AR).date().isoformat(),
            "local": lados["home"]["team"]["displayName"], "visitante": lados["away"]["team"]["displayName"],
            "goles_local": num(lados["home"].get("score")), "goles_visitante": num(lados["away"].get("score"))}
    st = {k: stats_de(lados[k].get("statistics")) for k in lados}
    if "corners" not in st["home"] or "amarillas" not in st["home"]:  # el resumen del día no trae todo: pido el detalle
        det = get(f"{B}/{liga}/summary", event=ev["id"])
        if det:
            for t in det.get("boxscore", {}).get("teams", []):
                lado = t.get("homeAway") or ("home" if str(t["team"]["id"]) == str(lados["home"]["team"]["id"]) else "away")
                st[lado] = {**st.get(lado, {}), **stats_de(t.get("statistics"))}
    for lado, nombre in (("home", "local"), ("away", "visitante")):
        for k, v in st.get(lado, {}).items():
            fila[f"{k}_{nombre}"] = v
    return fila  # aunque no traiga estadísticas: el resultado sirve para las ligas que solo están en ESPN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/apifootball")
    ap.add_argument("--minutos", type=float, default=40)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    f_part, f_dias = os.path.join(a.dir, "espn.csv"), os.path.join(a.dir, "espn_dias_v2.csv")
    previo = pd.read_csv(f_part) if os.path.exists(f_part) else pd.DataFrame(columns=["id"])
    dias = pd.read_csv(f_dias) if os.path.exists(f_dias) else pd.DataFrame(columns=["codigo", "fecha"])
    hechos = set(zip(dias.codigo, dias.fecha))
    hoy = datetime.now(AR).date()
    limite = time.time() + max(1.0, a.minutos - 3) * 60
    filas, nuevos_dias = [], []
    # Primero lo reciente (todas las ligas), después el historial hacia atrás
    pendientes = []
    for d in range(REVISAR_DIAS, -1, -1):
        for cod in LIGAS:
            pendientes.append((cod, hoy - timedelta(days=d), False))
    total = (hoy - DESDE).days
    for d in range(REVISAR_DIAS + 1, total + 1):
        for cod in LIGAS:
            dia = hoy - timedelta(days=d)
            if (cod, dia.isoformat()) not in hechos:
                pendientes.append((cod, dia, True))
    from concurrent.futures import ThreadPoolExecutor

    def un_dia(item):
        cod, dia, guardar = item
        if time.time() > limite:
            return None
        j = get(f"{B}/{LIGAS[cod]}/scoreboard", dates=dia.strftime("%Y%m%d"))
        out = []
        for ev in (j or {}).get("events", []):
            try:
                f = partido(cod, LIGAS[cod], ev)
            except (KeyError, IndexError, ValueError):
                f = None
            if f:
                out.append(f)
        return item, j is not None, out

    pedidos = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(un_dia, pendientes):
            if res is None:
                continue
            (cod, dia, guardar), ok, out = res
            pedidos += 1
            filas += out
            if guardar and ok:
                nuevos_dias.append({"codigo": cod, "fecha": dia.isoformat()})
            elif guardar and not ok:  # ESPN no tiene esa liga/fecha: se marca igual para no repetir
                nuevos_dias.append({"codigo": cod, "fecha": dia.isoformat()})
    if time.time() > limite:
        print("se terminó el tiempo; sigue en la próxima corrida")

    # Próximos 10 días (fixture): sirve para las ligas que football-data no tiene (Chile, Colombia)
    prox = []
    for d in range(0, 11):
        dia = hoy + timedelta(days=d)
        for cod, liga in LIGAS.items():
            j = get(f"{B}/{liga}/scoreboard", dates=dia.strftime("%Y%m%d"))
            for ev in (j or {}).get("events", []):
                try:
                    comp = ev["competitions"][0]
                    if comp.get("status", ev.get("status", {})).get("type", {}).get("state") != "pre" and d > 0:  # los de hoy van todos, para seguirlos en vivo
                        continue
                    lados = {c["homeAway"]: c for c in comp["competitors"]}
                    ini = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(AR)
                    prox.append({"codigo": cod, "fecha": ini.date().isoformat(), "hora": ini.strftime("%H:%M"),
                                 "inicio": ini.strftime("%Y-%m-%d %H:%M"), "local": lados["home"]["team"]["displayName"],
                                 "visitante": lados["away"]["team"]["displayName"]})
                except (KeyError, IndexError, ValueError):
                    pass
            time.sleep(0.2)
    pd.DataFrame(prox, columns=["codigo", "fecha", "hora", "inicio", "local", "visitante"]).to_csv(os.path.join(a.dir, "espn_proximos.csv"), index=False)
    print(f"ESPN próximos: {len(prox)} partidos")
    nuevo = pd.concat([previo, pd.DataFrame(filas)], ignore_index=True) if filas else previo
    if len(nuevo):
        nuevo = nuevo.drop_duplicates("id", keep="last").sort_values(["fecha", "codigo"])
    nuevo.to_csv(f_part, index=False)
    pd.concat([dias, pd.DataFrame(nuevos_dias)], ignore_index=True).drop_duplicates().to_csv(f_dias, index=False)
    faltan = len([p for p in pendientes if p[2]]) - len(nuevos_dias)
    print(f"ESPN: {pedidos} pedidos · {len(filas)} partidos leídos · total guardado {len(nuevo)} · días pendientes {faltan}")


if __name__ == "__main__":
    main()
