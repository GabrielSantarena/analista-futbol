"""Ligas actuales: resultados, xG, tiros y cuotas de football-data.co.uk + modelo para el prode.

football-data.co.uk publica CSV gratuitos que se actualizan cada pocos días:
- 22 divisiones europeas (mmz4281/<temporada>/<div>.csv) con goles, xG (desde 2026/27),
  tiros, tiros al arco, córners, tarjetas y cuotas de varias casas.
- 19 ligas "nuevas" (new/<país>.csv): Argentina, Brasil, México, MLS, Chile, Colombia,
  Japón, etc., con resultados y cuotas de cierre.
- Próximos partidos con cuotas: fixtures.csv (Europa) y new_league_fixtures.csv (resto).

El modelo de predicción es un Poisson de ataque/defensa por equipo, con ventaja de local
y más peso a los partidos recientes (decaimiento exponencial). Si la liga tiene xG,
puede entrenarse mezclando goles y xG, que es más estable que los goles solos.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

from .extraccion import ClienteHTTP

BASE = "https://www.football-data.co.uk"

EUROPA = {
    "E0": ("Inglaterra", "Premier League"), "E1": ("Inglaterra", "Championship"),
    "E2": ("Inglaterra", "League One"), "SC0": ("Escocia", "Premiership"),
    "SP1": ("España", "La Liga"), "SP2": ("España", "Segunda División"),
    "I1": ("Italia", "Serie A"), "I2": ("Italia", "Serie B"),
    "D1": ("Alemania", "Bundesliga"), "D2": ("Alemania", "2. Bundesliga"),
    "F1": ("Francia", "Ligue 1"), "F2": ("Francia", "Ligue 2"),
    "N1": ("Países Bajos", "Eredivisie"), "P1": ("Portugal", "Primeira Liga"),
    "B1": ("Bélgica", "Pro League"), "T1": ("Turquía", "Süper Lig"), "G1": ("Grecia", "Super League"),
}
NUEVAS = {
    "ARG": "Argentina", "BRA": "Brasil", "MEX": "México", "USA": "Estados Unidos", "CHL": "Chile",
    "COL": "Colombia", "JPN": "Japón", "CHN": "China", "AUT": "Austria", "DNK": "Dinamarca",
    "FIN": "Finlandia", "IRL": "Irlanda", "NOR": "Noruega", "POL": "Polonia", "ROU": "Rumania",
    "RUS": "Rusia", "SWE": "Suecia", "SWZ": "Suiza",
}
# Nombre del país en los CSV de fixtures de ligas nuevas → código
PAIS_A_CODIGO = {"Argentina": "ARG", "Brazil": "BRA", "Mexico": "MEX", "USA": "USA", "Chile": "CHL",
                 "Colombia": "COL", "Japan": "JPN", "China": "CHN", "Austria": "AUT", "Denmark": "DNK",
                 "Finland": "FIN", "Ireland": "IRL", "Norway": "NOR", "Poland": "POL", "Romania": "ROU",
                 "Russia": "RUS", "Sweden": "SWE", "Switzerland": "SWZ"}

COLUMNAS = ["codigo", "pais", "liga", "temporada", "fecha", "local", "visitante", "goles_local", "goles_visitante",
            "xg_local", "xg_visitante", "tiros_local", "tiros_visitante", "al_arco_local", "al_arco_visitante",
            "cuota_local", "cuota_empate", "cuota_visitante"]


def temporada_europea(hoy: date | None = None) -> str:
    """'2627' para la temporada 2026/27 (empieza en julio)."""
    hoy = hoy or date.today()
    y = hoy.year if hoy.month >= 7 else hoy.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _cliente():
    return ClienteHTTP(cache_dir="cache/football_data", pausa=(1.0, 2.0), referer=f"{BASE}/data.php")


def _leer_csv(texto: str) -> pd.DataFrame:
    df = pd.read_csv(StringIO(texto.lstrip("﻿")), on_bad_lines="skip", encoding_errors="replace")
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")].dropna(how="all")


def _num(df, col):
    return pd.to_numeric(df[col], errors="coerce") if col in df else np.nan


def normalizar_europa(df: pd.DataFrame, div: str, temporada: str) -> pd.DataFrame:
    pais, liga = EUROPA.get(div, ("?", div))
    out = pd.DataFrame({
        "codigo": div, "pais": pais, "liga": liga, "temporada": f"20{temporada[:2]}/{temporada[2:]}",
        "fecha": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
        "local": df["HomeTeam"].astype(str).str.strip(), "visitante": df["AwayTeam"].astype(str).str.strip(),
        "goles_local": _num(df, "FTHG"), "goles_visitante": _num(df, "FTAG"),
        "xg_local": _num(df, "HxG"), "xg_visitante": _num(df, "AxG"),
        "tiros_local": _num(df, "HS"), "tiros_visitante": _num(df, "AS"),
        "al_arco_local": _num(df, "HST"), "al_arco_visitante": _num(df, "AST"),
        "cuota_local": _num(df, "AvgH"), "cuota_empate": _num(df, "AvgD"), "cuota_visitante": _num(df, "AvgA"),
    })
    return out.dropna(subset=["fecha", "goles_local", "goles_visitante"])


def normalizar_nueva(df: pd.DataFrame, codigo: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "codigo": codigo, "pais": NUEVAS.get(codigo, codigo), "liga": df["League"].astype(str),
        "temporada": df["Season"].astype(str),
        "fecha": pd.to_datetime(df["Date"], dayfirst=True, errors="coerce"),
        "local": df["Home"].astype(str).str.strip(), "visitante": df["Away"].astype(str).str.strip(),
        "goles_local": _num(df, "HG"), "goles_visitante": _num(df, "AG"),
        "cuota_local": _num(df, "AvgCH"), "cuota_empate": _num(df, "AvgCD"), "cuota_visitante": _num(df, "AvgCA"),
    })
    for c in COLUMNAS:
        if c not in out:
            out[c] = np.nan
    return out[COLUMNAS].dropna(subset=["fecha", "goles_local", "goles_visitante"])


def descargar_europa(div: str, temporada: str | None = None, cliente: ClienteHTTP | None = None) -> pd.DataFrame:
    """Partidos jugados de una división europea. Sin caché para la temporada en curso."""
    temporada = temporada or temporada_europea()
    cli = cliente or _cliente()
    actual = temporada == temporada_europea()
    texto = cli.get_texto(f"{BASE}/mmz4281/{temporada}/{div}.csv", usar_cache=not actual)
    return normalizar_europa(_leer_csv(texto), div, temporada)[COLUMNAS]


def descargar_nueva(codigo: str, desde: date | str = "2025-01-01", cliente: ClienteHTTP | None = None) -> pd.DataFrame:
    """Partidos de una liga 'nueva' (todas sus temporadas en un archivo), desde una fecha."""
    cli = cliente or _cliente()
    texto = cli.get_texto(f"{BASE}/new/{codigo}.csv", usar_cache=False)
    df = normalizar_nueva(_leer_csv(texto), codigo)
    return df[df.fecha >= pd.Timestamp(desde)]


ZONA_FUENTE = "Europe/London"                      # football-data publica los horarios en hora del Reino Unido
ZONA_LOCAL = "America/Argentina/Buenos_Aires"


def a_hora_local(fechas: pd.Series, horas: pd.Series, zona: str = ZONA_LOCAL) -> pd.Series:
    """Fecha + hora del Reino Unido → fecha y hora en tu zona (sin zona horaria, para mostrar)."""
    from zoneinfo import ZoneInfo
    txt = fechas.dt.strftime("%Y-%m-%d") + " " + horas.fillna("").astype(str).str.slice(0, 5)
    dt = pd.to_datetime(txt, format="%Y-%m-%d %H:%M", errors="coerce")
    dt = dt.dt.tz_localize(ZoneInfo(ZONA_FUENTE), ambiguous="NaT", nonexistent="shift_forward")
    return dt.dt.tz_convert(ZoneInfo(zona)).dt.tz_localize(None)


def descargar_proximos(cliente: ClienteHTTP | None = None) -> pd.DataFrame:
    """Próximos partidos con cuotas promedio, de Europa y de las ligas nuevas (horario argentino)."""
    cli = cliente or _cliente()
    eu = _leer_csv(cli.get_texto(f"{BASE}/fixtures.csv", usar_cache=False))
    nu = _leer_csv(cli.get_texto(f"{BASE}/new_league_fixtures.csv", usar_cache=False))
    a = pd.DataFrame({
        "codigo": eu["Div"], "fecha": pd.to_datetime(eu["Date"], dayfirst=True, errors="coerce"), "hora": eu.get("Time"),
        "local": eu["HomeTeam"].astype(str).str.strip(), "visitante": eu["AwayTeam"].astype(str).str.strip(),
        "cuota_local": _num(eu, "AvgH"), "cuota_empate": _num(eu, "AvgD"), "cuota_visitante": _num(eu, "AvgA")})
    b = pd.DataFrame({
        "codigo": nu["Country"].map(PAIS_A_CODIGO), "fecha": pd.to_datetime(nu["Date"], dayfirst=True, errors="coerce"),
        "hora": nu.get("Time"), "local": nu["Home"].astype(str).str.strip(), "visitante": nu["Away"].astype(str).str.strip(),
        "cuota_local": _num(nu, "AvgH"), "cuota_empate": _num(nu, "AvgD"), "cuota_visitante": _num(nu, "AvgA")})
    px = pd.concat([a, b], ignore_index=True).dropna(subset=["codigo", "fecha"])
    inicio = a_hora_local(px.fecha, px.hora)
    px["inicio"] = inicio.fillna(px.fecha)
    px["fecha"] = px.inicio.dt.normalize()
    px["hora"] = inicio.dt.strftime("%H:%M").fillna("")
    return px.sort_values("inicio").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tablas
# ---------------------------------------------------------------------------
def _largo(partidos: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo y partido (local y visitante)."""
    p = partidos.reindex(columns=list(dict.fromkeys([*partidos.columns, *COLUMNAS])))
    loc = pd.DataFrame({"fecha": p.fecha, "equipo": p.local, "rival": p.visitante, "condicion": "L",
                        "gf": p.goles_local, "gc": p.goles_visitante, "xgf": p.xg_local, "xgc": p.xg_visitante,
                        "tiros_f": p.tiros_local, "tiros_c": p.tiros_visitante,
                        "arco_f": p.al_arco_local, "arco_c": p.al_arco_visitante})
    vis = pd.DataFrame({"fecha": p.fecha, "equipo": p.visitante, "rival": p.local, "condicion": "V",
                        "gf": p.goles_visitante, "gc": p.goles_local, "xgf": p.xg_visitante, "xgc": p.xg_local,
                        "tiros_f": p.tiros_visitante, "tiros_c": p.tiros_local,
                        "arco_f": p.al_arco_visitante, "arco_c": p.al_arco_local})
    d = pd.concat([loc, vis], ignore_index=True).sort_values("fecha")
    d["pts"] = np.select([d.gf > d.gc, d.gf == d.gc], [3, 1], 0)
    d["res"] = np.select([d.gf > d.gc, d.gf == d.gc], ["G", "E"], "P")
    return d


def tabla_posiciones(partidos: pd.DataFrame) -> pd.DataFrame:
    """Tabla con puntos, goles, xG (si hay), tiros y forma de los últimos 5."""
    d = _largo(partidos)
    t = d.groupby("equipo").agg(
        pj=("pts", "size"), g=("res", lambda r: (r == "G").sum()), e=("res", lambda r: (r == "E").sum()),
        p=("res", lambda r: (r == "P").sum()), gf=("gf", "sum"), gc=("gc", "sum"), pts=("pts", "sum"),
        xgf=("xgf", lambda s: s.sum(min_count=1)), xgc=("xgc", lambda s: s.sum(min_count=1)),
        tiros_f=("tiros_f", lambda s: s.sum(min_count=1)), tiros_c=("tiros_c", lambda s: s.sum(min_count=1)),
        forma=("res", lambda r: "".join(r.tail(5)))).reset_index()
    t["dg"] = t.gf - t.gc
    t["xg_dif_pp"] = (t.xgf - t.xgc) / t.pj
    t["pts_pp"] = t.pts / t.pj
    t = t.sort_values(["pts", "dg", "gf"], ascending=False).reset_index(drop=True)
    t.insert(0, "pos", range(1, len(t) + 1))
    return t


def historial_equipo(partidos: pd.DataFrame, equipo: str) -> pd.DataFrame:
    d = _largo(partidos)
    return d[d.equipo == equipo].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Modelo de predicción (Poisson ataque/defensa)
# ---------------------------------------------------------------------------
def prob_mercado(c_local, c_empate, c_visitante) -> np.ndarray:
    """Probabilidades implícitas en las cuotas, sin el margen de la casa."""
    inv = 1 / np.array([c_local, c_empate, c_visitante], dtype=float)
    return inv / inv.sum(axis=0)


@dataclass
class Prediccion:
    p_local: float
    p_empate: float
    p_visitante: float
    goles_esp_local: float
    goles_esp_visitante: float
    p_over_25: float
    marcador_probable: str
    p_over_15: float = 0.0
    p_over_35: float = 0.0
    p_ambos_marcan: float = 0.0
    p_valla_local: float = 0.0       # el local no recibe goles
    p_valla_visitante: float = 0.0   # el visitante no recibe goles
    p_local_por_2: float = 0.0       # hándicap: local gana por 2 o más
    p_visitante_por_2: float = 0.0
    top_marcadores: str = ""         # "1-0 14% · 1-1 12% · 2-1 9%"


class ModeloPoisson:
    """Goles ~ Poisson(exp(ventaja_local + ataque_equipo − defensa_rival)).

    - vida_media_dias: cada cuántos días un partido pesa la mitad (decaimiento exponencial).
    - peso_xg: 0 = solo goles; 0.5 = mitad goles, mitad xG (si la liga tiene xG).
    - alpha: regularización; evita valores extremos en equipos con pocos partidos.
    """

    def __init__(self, vida_media_dias: float = 120, peso_xg: float = 0.5, alpha: float = 0.01):
        self.vida_media = vida_media_dias
        self.peso_xg = peso_xg
        self.alpha = alpha

    def fit(self, partidos: pd.DataFrame, hasta: pd.Timestamp | None = None):
        p = partidos if hasta is None else partidos[partidos.fecha < hasta]
        p = p.dropna(subset=["goles_local", "goles_visitante"])
        self.equipos_ = sorted(set(p.local) | set(p.visitante))
        idx = {e: i for i, e in enumerate(self.equipos_)}
        n, k = len(p), len(self.equipos_)
        ref = hasta if hasta is not None else p.fecha.max()
        w = 0.5 ** ((ref - p.fecha).dt.days.clip(lower=0).to_numpy() / self.vida_media)

        def objetivo(g, xg):
            g = g.to_numpy(dtype=float)
            xg = xg.to_numpy(dtype=float)
            return np.where(np.isnan(xg), g, (1 - self.peso_xg) * g + self.peso_xg * xg)

        X = np.zeros((2 * n, 2 * k + 1))
        il = p.local.map(idx).to_numpy()
        iv = p.visitante.map(idx).to_numpy()
        filas = np.arange(n)
        X[filas, il] = 1            # ataque local
        X[filas, k + iv] = -1       # defensa visitante
        X[filas, 2 * k] = 1         # ventaja de local
        X[n + filas, iv] = 1
        X[n + filas, k + il] = -1
        y = np.concatenate([objetivo(p.goles_local, p.xg_local), objetivo(p.goles_visitante, p.xg_visitante)])
        self.reg_ = PoissonRegressor(alpha=self.alpha, max_iter=1000).fit(X, y, sample_weight=np.concatenate([w, w]))
        c = self.reg_.coef_
        self.ataque_ = pd.Series(c[:k], index=self.equipos_)
        self.defensa_ = pd.Series(c[k:2 * k], index=self.equipos_)
        self.ventaja_local_ = float(np.exp(c[2 * k]))
        self.intercepto_ = float(self.reg_.intercept_)
        # Ajuste de empates: el Poisson simple suele dar menos empates de los que hay
        # (la liga argentina es muy empatadora). Calibramos con la tasa real de la liga.
        self.factor_empate_ = 1.0
        reales = (p.goles_local == p.goles_visitante).to_numpy(dtype=float)
        pred = np.array([self._matriz(l, v)[1] for l, v in zip(p.local, p.visitante)])
        if pred.sum() > 0:
            self.factor_empate_ = float(np.clip(np.average(reales, weights=w) / np.average(pred, weights=w), 0.8, 1.5))
        return self

    def _matriz(self, local, visitante, max_goles=10):
        ll, lv = self.lambdas(local, visitante)
        g = np.arange(max_goles + 1)
        m = np.outer(poisson.pmf(g, ll), poisson.pmf(g, lv))
        return m / m.sum(), float(np.trace(m) / m.sum()), ll, lv

    def lambdas(self, local: str, visitante: str) -> tuple[float, float]:
        a = self.ataque_.get(local, 0.0)
        d = self.defensa_.get(local, 0.0)
        av = self.ataque_.get(visitante, 0.0)
        dv = self.defensa_.get(visitante, 0.0)
        h = np.log(self.ventaja_local_)
        return (float(np.exp(self.intercepto_ + h + a - dv)), float(np.exp(self.intercepto_ + av - d)))

    def predecir(self, local: str, visitante: str, max_goles: int = 10) -> Prediccion:
        m, _, ll, lv = self._matriz(local, visitante, max_goles)
        m[np.diag_indices_from(m)] *= getattr(self, "factor_empate_", 1.0)
        m /= m.sum()
        g = np.arange(max_goles + 1)
        i, j = np.unravel_index(m.argmax(), m.shape)
        tot = np.add.outer(g, g)
        dif = np.subtract.outer(g, g)  # goles local - goles visitante
        orden = np.dstack(np.unravel_index(np.argsort(-m, axis=None)[:3], m.shape))[0]
        top = " · ".join(f"{a}-{b} {m[a, b]:.0%}" for a, b in orden)
        return Prediccion(float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum()),
                          ll, lv, float(m[tot > 2.5].sum()), f"{i}-{j}",
                          p_over_15=float(m[tot > 1.5].sum()), p_over_35=float(m[tot > 3.5].sum()),
                          p_ambos_marcan=float(m[1:, 1:].sum()), p_valla_local=float(m[:, 0].sum()),
                          p_valla_visitante=float(m[0, :].sum()), p_local_por_2=float(m[dif >= 2].sum()),
                          p_visitante_por_2=float(m[dif <= -2].sum()), top_marcadores=top)

    def ranking(self) -> pd.DataFrame:
        """Fuerza de cada equipo: ataque y defensa en goles esperados contra un rival promedio."""
        base = np.exp(self.intercepto_)
        r = pd.DataFrame({"equipo": self.equipos_,
                          "ataque": base * np.exp(self.ataque_.values) * np.sqrt(self.ventaja_local_),
                          "defensa": base * np.exp(-self.defensa_.values) * np.sqrt(self.ventaja_local_)})
        r["balance"] = r.ataque - r.defensa
        return r.sort_values("balance", ascending=False).reset_index(drop=True)


def consejo_prode(p_l: float, p_e: float, p_v: float) -> dict:
    """1X2 más probable y la mejor doble oportunidad, con un aviso si el partido es parejo."""
    uno = max([("1", p_l), ("X", p_e), ("2", p_v)], key=lambda t: t[1])
    doble = max([("1X", p_l + p_e), ("X2", p_e + p_v), ("12", p_l + p_v)], key=lambda t: t[1])
    confianza = "alta" if uno[1] >= 0.55 else ("media" if uno[1] >= 0.45 else "baja (partido parejo)")
    return {"1x2": uno[0], "p_1x2": round(uno[1], 3), "doble": doble[0], "p_doble": round(doble[1], 3),
            "confianza": confianza}


def predecir_partidos(modelo: ModeloPoisson, proximos: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for r in proximos.itertuples():
        pr = modelo.predecir(r.local, r.visitante)
        fila = {"fecha": r.fecha, "hora": getattr(r, "hora", ""), "inicio": getattr(r, "inicio", r.fecha),
                "local": r.local, "visitante": r.visitante,
                "p_local": pr.p_local, "p_empate": pr.p_empate, "p_visitante": pr.p_visitante,
                "goles_esp_local": pr.goles_esp_local, "goles_esp_visitante": pr.goles_esp_visitante,
                "p_over_25": pr.p_over_25, "marcador_probable": pr.marcador_probable,
                "p_over_15": pr.p_over_15, "p_over_35": pr.p_over_35, "p_ambos_marcan": pr.p_ambos_marcan,
                "p_valla_local": pr.p_valla_local, "p_valla_visitante": pr.p_valla_visitante,
                "p_local_por_2": pr.p_local_por_2, "p_visitante_por_2": pr.p_visitante_por_2,
                "top_marcadores": pr.top_marcadores,
                "equipo_nuevo": r.local not in modelo.ataque_.index or r.visitante not in modelo.ataque_.index,
                **consejo_prode(pr.p_local, pr.p_empate, pr.p_visitante)}
        cuotas = [getattr(r, c, np.nan) for c in ("cuota_local", "cuota_empate", "cuota_visitante")]
        if all(pd.notna(cuotas)):
            m = prob_mercado(*cuotas)
            fila.update({"mercado_local": m[0], "mercado_empate": m[1], "mercado_visitante": m[2]})
        filas.append(fila)
    return pd.DataFrame(filas)


def backtest(partidos: pd.DataFrame, desde: pd.Timestamp | None = None, cada_dias: int = 7, **kw) -> pd.DataFrame:
    """Simula la temporada: cada semana entrena con lo anterior y predice esa semana.

    Devuelve una fila por partido con la predicción del modelo, la del mercado y el resultado.
    """
    p = partidos.sort_values("fecha")
    desde = desde or (p.fecha.min() + pd.Timedelta(days=60))
    filas = []
    corte = desde
    while corte <= p.fecha.max():
        fin = corte + pd.Timedelta(days=cada_dias)
        semana = p[(p.fecha >= corte) & (p.fecha < fin)]
        historia = p[p.fecha < corte]
        if len(semana) and len(historia) >= 30:
            m = ModeloPoisson(**kw).fit(historia, hasta=corte)
            pr = predecir_partidos(m, semana)
            pr["goles_local"] = semana.goles_local.values
            pr["goles_visitante"] = semana.goles_visitante.values
            pr["resultado"] = np.select([semana.goles_local.values > semana.goles_visitante.values,
                                         semana.goles_local.values == semana.goles_visitante.values], ["1", "X"], "2")
            filas.append(pr)
        corte = fin
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def evaluar_backtest(bt: pd.DataFrame) -> dict:
    """Aciertos en 1X2 y doble oportunidad, y Brier del modelo contra el mercado."""
    if bt.empty:
        return {}
    y = np.stack([(bt.resultado == "1"), (bt.resultado == "X"), (bt.resultado == "2")], axis=1).astype(float)
    pm = bt[["p_local", "p_empate", "p_visitante"]].to_numpy()
    out = {"partidos": int(len(bt)),
           "acierto_1x2": round(float((bt["1x2"] == bt.resultado).mean()), 3),
           "acierto_doble": round(float(bt.apply(lambda r: r.resultado in r.doble, axis=1).mean()), 3),
           "brier_modelo": round(float(((pm - y) ** 2).sum(axis=1).mean()), 4)}
    if "mercado_local" in bt:
        ok = bt.mercado_local.notna()
        pk = bt.loc[ok, ["mercado_local", "mercado_empate", "mercado_visitante"]].to_numpy()
        favorito = np.array(["1", "X", "2"])[pk.argmax(axis=1)]
        out.update({"acierto_1x2_mercado": round(float((favorito == bt.loc[ok, "resultado"].to_numpy()).mean()), 3),
                    "brier_mercado": round(float(((pk - y[ok.to_numpy()]) ** 2).sum(axis=1).mean()), 4)})
        # Combinado: promedio de modelo y casas (lo que muestra el dashboard como probabilidad principal)
        pc = (pm[ok.to_numpy()] + pk) / 2
        res = bt.loc[ok, "resultado"].to_numpy()
        pick = np.array(["1", "X", "2"])[pc.argmax(axis=1)]
        dobles = np.array(["1X", "X2", "12"])[np.stack([pc[:, 0] + pc[:, 1], pc[:, 1] + pc[:, 2], pc[:, 0] + pc[:, 2]], axis=1).argmax(axis=1)]
        out.update({"acierto_1x2_combinado": round(float((pick == res).mean()), 3),
                    "acierto_doble_combinado": round(float(np.mean([r in d for r, d in zip(res, dobles)])), 3),
                    "brier_combinado": round(float(((pc - y[ok.to_numpy()]) ** 2).sum(axis=1).mean()), 4)})
    return out
