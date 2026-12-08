"""Paso 4: ligas actuales (football-data.co.uk) + predicciones para el prode.

Baja resultados, xG (Europa), tiros y cuotas; entrena un modelo Poisson por liga;
predice los próximos partidos y mide cómo le habría ido en lo que va de la temporada.

Uso:
    python scripts/04_ligas.py                       # ligas por defecto
    python scripts/04_ligas.py --ligas ARG E0 SP1    # solo algunas
    python scripts/04_ligas.py --todas               # las 35 ligas disponibles

Correrlo desde tu PC o Colab (football-data.co.uk tiene que ser accesible).
Los archivos se actualizan cada 2-3 días: volvé a correrlo antes de cada fecha.
"""
import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol import ligas as L  # noqa: E402
from futbol.extraccion import configurar_logging  # noqa: E402

POR_DEFECTO = ["ARG", "BRA", "CHL", "COL", "BOL", "PER", "ECU", "URU", "PAR", "VEN", "MEX", "USA", "CRC",
               "E0", "E1", "E2", "E3", "EC", "SC0", "SC1", "SC2", "SC3", "SP1", "SP2", "I1", "I2", "D1", "D2", "F1", "F2",
               "N1", "P1", "B1", "T1", "G1", "AUT", "SWZ", "NOR", "SWE", "DNK", "FIN", "POL", "ROU", "IRL", "RUS",
               "JPN", "CHN", "KSA", "AUS"]
SALIDA = Path("data/ligas")


def temporada_anterior(t: str) -> str:
    a = int(t[:2]) - 1
    return f"{a:02d}{a + 1:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ligas", nargs="*", default=POR_DEFECTO)
    ap.add_argument("--todas", action="store_true")
    ap.add_argument("--sin-backtest", action="store_true")
    args = ap.parse_args()
    codigos = list(L.EUROPA) + list(L.NUEVAS) if args.todas else args.ligas
    SALIDA.mkdir(parents=True, exist_ok=True)
    log = configurar_logging("data/errores_extraccion.log")

    temp = L.temporada_europea()
    partidos = []
    for c in codigos:
        try:
            if c in L.EUROPA:
                # Temporada actual + anterior (la anterior pesa poco por el decaimiento, pero ayuda al arranque)
                df = pd.concat([L.descargar_europa(c, temporada_anterior(temp)), L.descargar_europa(c, temp)])
            elif c in L.SOLO_ESPN:
                f = Path("data/apifootball/espn.csv")
                if not f.exists():
                    log.warning("%s: todavía no hay datos de ESPN", c)
                    continue
                df = L.desde_espn(pd.read_csv(f), c)
                df = df[df.fecha >= pd.Timestamp(date.today() - timedelta(days=550))]
                if len(df) < 30:
                    log.warning("%s: todavía pocos partidos de ESPN (%d); se agrega cuando haya más", c, len(df))
                    continue
            elif c in L.NUEVAS:
                df = L.descargar_nueva(c, desde=date.today() - timedelta(days=550))
            else:
                log.warning("Código de liga desconocido: %s", c)
                continue
            partidos.append(df)
            log.info("%s: %d partidos", c, len(df))
        except Exception as e:
            log.error("No se pudo bajar %s: %s", c, e)
    if not partidos:
        sys.exit("No se bajó ninguna liga. Revisá la conexión o data/errores_extraccion.log")
    partidos = pd.concat(partidos, ignore_index=True)
    # Córners, tarjetas y remates de las ligas de América (los junta scripts/06_recolectar_api.py día a día)
    # Datos extra que se juntan día a día (ver .github/workflows/recolectar.yml): estadísticas de América
    # (API-Football, ESPN, Highlightly), xG y árbitro. Cada fuente completa lo que falta, sin pisar.
    extra = Path("data/apifootball")
    partidos = partidos.reindex(columns=list(dict.fromkeys([*partidos.columns, *L.COLUMNAS])))
    if (extra / "espn.csv").exists():  # resultados que football-data todavía no publicó
        partidos = L.completar_resultados(partidos, pd.read_csv(extra / "espn.csv"))
    for archivo, fuente in (("estadisticas.csv", "API-Football"), ("highlightly.csv", "Highlightly"), ("espn.csv", "ESPN")):
        if (extra / archivo).exists():
            partidos = L.agregar_estadisticas_api(partidos, pd.read_csv(extra / archivo), fuente)
    arbitros = pd.read_csv(extra / "arbitros.csv") if (extra / "arbitros.csv").exists() else pd.DataFrame()
    if len(arbitros):
        jugados = arbitros[arbitros.estado.isin(["FT", "AET", "PEN"])][["codigo", "fecha", "local", "visitante", "goles_local", "goles_visitante", "arbitro"]]
        partidos = L.agregar_estadisticas_api(partidos, jugados, "Árbitros")
    partidos.to_parquet(SALIDA / "partidos.parquet", index=False)

    proximos = L.descargar_proximos()
    fpx = Path("data/apifootball/espn_proximos.csv")
    if fpx.exists():  # próximos de las ligas que solo están en ESPN (sin cuotas)
        ep = pd.read_csv(fpx, parse_dates=["fecha", "inicio"])
        ep = ep[ep.codigo.isin(list(L.SOLO_ESPN))]
        proximos = pd.concat([proximos, ep], ignore_index=True).sort_values("inicio").reset_index(drop=True)
    # Los que vienen y los de hoy que ya empezaron (hora argentina), para seguirlos en vivo
    ahora_ar = pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").tz_localize(None)
    proximos = proximos[proximos.codigo.isin(codigos) & (proximos.inicio >= min(ahora_ar - pd.Timedelta(hours=3), ahora_ar.normalize()))]
    # Los que ya tienen resultado cargado salen de la lista: van a "Resultados" (y así no se predicen sabiendo el final)
    proximos = proximos.reset_index(drop=True)
    jugados = [i for i, r in proximos[proximos.inicio < ahora_ar].iterrows() if L._emparejar(partidos, r, con_marcador=False) is not None]
    proximos = proximos.drop(index=jugados)
    if len(arbitros) and len(proximos):
        proximos = L.asignar_arbitro(proximos.reset_index(drop=True), arbitros)

    predicciones, rankings, metricas, backtests = [], [], {}, []
    for c, p in partidos.groupby("codigo"):
        # Liga actual = última temporada; el modelo usa todo con decaimiento
        modelo = L.ModeloPoisson().fit(p)
        stats = L.ModeloEstadisticas().fit(p)
        r = modelo.ranking()
        rs = stats.ranking()
        if len(rs):
            r = r.merge(rs, on="equipo", how="left")
        r.insert(0, "codigo", c)
        rankings.append(r)
        if not args.sin_backtest:
            ultima = p[p.temporada == p.temporada.max()]
            desde = ultima.fecha.min() + pd.Timedelta(days=21)
            bt = L.backtest(p, desde=desde)
            if len(bt):
                bt.insert(0, "codigo", c)
                backtests.append(bt)
                metricas[c] = L.evaluar_backtest(bt)
                log.info("%s backtest: %s", c, metricas[c])
        # El árbitro solo cambia las predicciones si en el backtest de esta liga mejoró las tarjetas
        m = metricas.get(c, {})
        stats.usar_arbitro = {n for n in ("tarjetas", "faltas") if m.get(f"arbitro_{n}_brier_con", 9) < m.get(f"arbitro_{n}_brier_sin", 0)}
        if c in metricas:
            metricas[c]["arbitro_en_uso"] = sorted(stats.usar_arbitro)
        px = proximos[proximos.codigo == c]
        if len(px):
            pr = L.predecir_partidos(modelo, px, stats)
            pr.insert(0, "codigo", c)
            pr["arbitro_en_uso"] = "tarjetas" in stats.usar_arbitro
            pr["arbitro_faltas_en_uso"] = "faltas" in stats.usar_arbitro
            predicciones.append(pr)

    pd.concat(rankings).to_parquet(SALIDA / "ranking.parquet", index=False)
    (pd.concat(predicciones) if predicciones else pd.DataFrame()).to_parquet(SALIDA / "predicciones.parquet", index=False)
    if backtests:
        pd.concat(backtests).to_parquet(SALIDA / "backtest.parquet", index=False)
    json.dump({"actualizado": str(pd.Timestamp.now(tz="America/Argentina/Buenos_Aires").date()), "backtest": metricas}, open(SALIDA / "metricas.json", "w"),
              ensure_ascii=False, indent=1)
    log.info("Listo: %d partidos, %d predicciones", len(partidos), sum(len(x) for x in predicciones))


if __name__ == "__main__":
    main()
