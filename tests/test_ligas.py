"""Pruebas del módulo de ligas con datos simulados y con el formato real de los CSV."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol import ligas as L  # noqa: E402


def liga_simulada(n_equipos=20, vueltas=2, semilla=0, ventaja=1.3):
    rng = np.random.default_rng(semilla)
    eq = [f"Equipo {i:02d}" for i in range(n_equipos)]
    ata = rng.normal(0, 0.3, n_equipos)
    dfn = rng.normal(0, 0.3, n_equipos)
    filas, fecha = [], pd.Timestamp("2026-01-10")
    for v in range(vueltas):
        for i in range(n_equipos):
            for j in range(n_equipos):
                if i == j:
                    continue
                ll = 1.25 * ventaja ** 0.5 * np.exp(ata[i] - dfn[j])
                lv = 1.25 / ventaja ** 0.5 * np.exp(ata[j] - dfn[i])
                gl, gv = rng.poisson(ll), rng.poisson(lv)
                filas.append({"codigo": "SIM", "pais": "Sim", "liga": "Simulada", "temporada": "2026", "fecha": fecha,
                              "local": eq[i], "visitante": eq[j], "goles_local": gl, "goles_visitante": gv,
                              "xg_local": ll * rng.uniform(0.8, 1.2), "xg_visitante": lv * rng.uniform(0.8, 1.2),
                              "cuota_local": np.nan, "cuota_empate": np.nan, "cuota_visitante": np.nan})
                fecha += pd.Timedelta(hours=8)
    return pd.DataFrame(filas), pd.Series(ata + dfn, index=eq)  # dfn alto = buena defensa


def test_modelo_recupera_fuerzas():
    df, fuerza = liga_simulada()
    m = L.ModeloPoisson(vida_media_dias=10_000, peso_xg=0.5).fit(df)
    r = m.ranking().set_index("equipo")
    corr = np.corrcoef(r.loc[fuerza.index, "balance"], fuerza)[0, 1]
    print(f"correlación fuerza real vs estimada: {corr:.3f} · ventaja local estimada: {m.ventaja_local_:.2f}")
    assert corr > 0.85
    assert 1.1 < m.ventaja_local_ < 1.5
    p = m.predecir(fuerza.idxmax(), fuerza.idxmin())
    assert abs(p.p_local + p.p_empate + p.p_visitante - 1) < 1e-9
    assert p.p_local > 0.6


def test_backtest_y_tabla():
    df, _ = liga_simulada(vueltas=2, semilla=1)
    bt = L.backtest(df, cada_dias=14, vida_media_dias=10_000)
    ev = L.evaluar_backtest(bt)
    print("backtest:", ev)
    assert ev["acierto_1x2"] > 0.4 and ev["acierto_doble"] > 0.65
    t = L.tabla_posiciones(df)
    assert t.pj.eq(2 * 19 * 2).all() and t.pts.sum() == 3 * len(df) - (df.goles_local == df.goles_visitante).sum()


def test_formatos_reales():
    eu = ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,Referee,HxG,AxG,HS,AS,HST,AST,AvgH,AvgD,AvgA\n"
          "E0,21/08/2026,20:00,Arsenal,Coventry,3,0,H,2,0,H,T Bramall,1.88,0.2,20,4,6,1,1.2,7,13\n"
          "E0,23/11/2026,20:00,Brentford,Everton,4,0,H,2,0,H,C Pawson,2.77,0.23,21,4,7,2,2.15,3.5,3.3\n")
    e = L.normalizar_europa(L._leer_csv(eu), "E0", "2627")
    assert e.loc[0, "xg_local"] == 1.88 and e.loc[1, "fecha"] == pd.Timestamp("2026-11-23")
    nu = ("Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,MaxCH,MaxCD,MaxCA,AvgCH,AvgCD,AvgCA,BFECH,BFECD,BFECA,B365CH,B365CD,B365CA,,,,,,,\n"
          "Argentina,Liga Profesional,2026,23/11/2026,20:00,Gimnasia L.P.,Newells Old Boys,2,2,D,,,,2.2,3.2,3.6,2.16,3.05,3.44,2.36,3.15,3.8,2.2,3.1,3.6,,,,,,,\n")
    n = L.normalizar_nueva(L._leer_csv(nu), "ARG")
    assert n.loc[0, "local"] == "Gimnasia L.P." and n.loc[0, "cuota_empate"] == 3.05 and np.isnan(n.loc[0, "xg_local"])
    pm = L.prob_mercado(2.16, 3.05, 3.44)
    assert abs(pm.sum() - 1) < 1e-9
    print("formatos OK; probas mercado:", pm.round(3))
    assert L.temporada_europea(pd.Timestamp("2026-11-25").date()) == "2627"
    assert L.temporada_europea(pd.Timestamp("2027-03-01").date()) == "2627"


class _ClienteFalso:
    def __init__(self, textos):
        self.textos = textos

    def get_texto(self, url, **kw):
        return next(v for k, v in self.textos.items() if url.endswith(k))


def test_proximos_y_prediccion():
    cli = _ClienteFalso({
        "/fixtures.csv": "Div,Date,Time,HomeTeam,AwayTeam,Referee,B365H,B365D,B365A,AvgH,AvgD,AvgA\n"
                         "E0,28/11/2026,15:00,Equipo 00,Equipo 01,X,2,3.4,3.6,2.05,3.35,3.55\n",
        "/new_league_fixtures.csv": "Country,League,Date,Time,Home,Away,PSH,PSD,PSA,MaxH,MaxD,MaxA,AvgH,AvgD,AvgA\n"
                                    "Argentina,Liga Profesional,26/11/2026,00:00,Boca Juniors,Ind. Rivadavia,,,,1.65,3.8,6.25,1.6,3.64,5.59\n",
    })
    px = L.descargar_proximos(cli)
    assert list(px.codigo) == ["ARG", "E0"]  # ordenados por horario (argentino)
    assert px.hora.iloc[0] == "21:00" and str(px.fecha.iloc[0].date()) == "2026-11-25"  # 00:00 UK → 21:00 ARG
    assert px.cuota_visitante.iloc[0] == 5.59
    df, _ = liga_simulada(semilla=2)
    m = L.ModeloPoisson().fit(df)
    pr = L.predecir_partidos(m, px)
    assert pr.equipo_nuevo.tolist() == [True, False]
    assert {"1x2", "doble", "mercado_local"} <= set(pr.columns)
    print(pr[["local", "visitante", "p_local", "p_empate", "p_visitante", "1x2", "doble", "confianza"]].round(2).to_string())


def test_completar_resultados():
    base = []
    for i in range(4):
        a, b = ("Rosario Central", "Boca Juniors") if i % 2 else ("Boca Juniors", "Rosario Central")
        base.append({"codigo": "ARG", "pais": "Argentina", "liga": "LPF", "temporada": "2026",
                     "fecha": pd.Timestamp("2026-11-01") + pd.Timedelta(days=7 * i), "local": a, "visitante": b,
                     "goles_local": i, "goles_visitante": 0})
    p = pd.DataFrame(base).reindex(columns=L.COLUMNAS)
    espn = p[["codigo", "fecha", "local", "visitante", "goles_local", "goles_visitante"]].copy()
    nuevo = {"codigo": "ARG", "fecha": pd.Timestamp("2026-11-29"), "local": "Boca Juniors", "visitante": "Rosario Central",
             "goles_local": 2, "goles_visitante": 1}
    desconocido = {**nuevo, "local": "Equipo Nuevo"}
    espn = pd.concat([espn, pd.DataFrame([nuevo, desconocido])], ignore_index=True)
    q = L.completar_resultados(p, espn)
    assert len(q) == len(p) + 1 and q.iloc[-1].temporada == "2026" and q.iloc[-1].goles_local == 2
    assert len(L.completar_resultados(q, espn)) == len(q)  # no duplica


if __name__ == "__main__":
    test_formatos_reales(); test_modelo_recupera_fuerzas(); test_backtest_y_tabla(); test_proximos_y_prediccion(); test_completar_resultados(); print("todo OK")
