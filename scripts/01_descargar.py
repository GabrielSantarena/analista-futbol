"""Paso 1: descarga StatsBomb Open Data y arma las tablas base.

- Ligas (entrenamiento del xG): solo los tiros.
- Torneos (análisis): tiros, minutos, acciones por jugador, red de pases y toques.

Uso:  python scripts/01_descargar.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol import features as F  # noqa: E402
from futbol.extraccion import ClienteHTTP, StatsBomb, configurar_logging  # noqa: E402

DATA = Path("data")
DATA.mkdir(exist_ok=True)
log = configurar_logging("data/errores_extraccion.log")

ENTRENAMIENTO = [(2, 27, "Premier League 2015/16"), (12, 27, "Serie A 2015/16"), (11, 27, "La Liga 2015/16"),
                 (7, 27, "Ligue 1 2015/16"), (9, 27, "Bundesliga 2015/16"), (9, 281, "Bundesliga 2023/24")]
TORNEOS = [(43, 106, "Mundial 2022"), (223, 282, "Copa América 2024"), (55, 282, "Euro 2024")]

# Sin caché para las ligas (son ~1.800 archivos grandes); con caché para los torneos
sb_ligas = StatsBomb(ClienteHTTP(cache_dir=None, pausa=None))
sb_torneos = StatsBomb(ClienteHTTP(cache_dir="cache/statsbomb", pausa=None))


def info_partido(m, etiqueta, rol):
    return {"match_id": m["match_id"], "competicion": etiqueta, "rol": rol, "fecha": m["match_date"],
            "etapa": m.get("competition_stage.name"), "local": m["home_team.home_team_name"],
            "visitante": m["away_team.away_team_name"], "goles_local": m["home_score"], "goles_visitante": m["away_score"]}


def proc_liga(m, etiqueta):
    info = info_partido(m, etiqueta, "train")
    ev = sb_ligas.eventos_crudos(m["match_id"])
    return {"tiros": F.tiros_de_partido(ev, {"match_id": m["match_id"], "competicion": etiqueta, "rol": "train"})}


def proc_torneo(m, etiqueta):
    mid = m["match_id"]
    ev = sb_torneos.eventos_crudos(mid)
    al = sb_torneos.alineaciones(mid)
    base = {"match_id": mid, "competicion": etiqueta}
    nodos, aristas = F.red_de_pases(ev, al)
    mins = {(r["jugador"]): r for r in F.minutos_jugados(al, ev)}
    acc = F.acciones_de_partido(ev)
    jp = []
    for a in acc:
        r = mins.get(a["jugador"], {})
        jp.append({**base, **a, "minutos": r.get("minutos", 0), "posicion": r.get("posicion"), "titular": r.get("titular", 0)})
    return {
        "tiros": F.tiros_de_partido(ev, {**base, "rol": "test"}),
        "jugadores_partido": jp,
        "red_nodos": [{**base, **n} for n in nodos],
        "red_aristas": [{**base, **a} for a in aristas],
        "toques": [{**base, **t} for t in F.toques_grilla(ev)],
    }


def main():
    tareas, partidos = [], []
    for cid, sid, et in ENTRENAMIENTO:
        df = sb_ligas.partidos(cid, sid)
        partidos += [info_partido(m, et, "train") for m in df.to_dict("records")]
        tareas += [(proc_liga, m, et) for m in df.to_dict("records")]
    for cid, sid, et in TORNEOS:
        df = sb_torneos.partidos(cid, sid)
        partidos += [info_partido(m, et, "test") for m in df.to_dict("records")]
        tareas += [(proc_torneo, m, et) for m in df.to_dict("records")]
    log.info("Partidos a procesar: %d", len(tareas))

    salida = {}
    fallidos = 0
    with ThreadPoolExecutor(24) as ex:
        futuros = {ex.submit(f, m, et): m["match_id"] for f, m, et in tareas}
        for i, fu in enumerate(as_completed(futuros), 1):
            try:
                for k, v in fu.result().items():
                    salida.setdefault(k, []).extend(v)
            except Exception as e:  # un partido roto no frena todo
                fallidos += 1
                log.error("Partido %s falló: %s", futuros[fu], e)
            if i % 300 == 0:
                log.info("%d/%d partidos", i, len(tareas))

    pd.DataFrame(partidos).to_parquet(DATA / "partidos.parquet", index=False)
    for k, v in salida.items():
        pd.DataFrame(v).to_parquet(DATA / f"{k}.parquet", index=False)
        log.info("%s: %d filas", k, len(v))
    log.info("Listo. Partidos fallidos: %d", fallidos)


if __name__ == "__main__":
    main()
