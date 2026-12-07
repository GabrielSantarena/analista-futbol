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

from dataclasses import dataclass, field
from datetime import date
from io import StringIO

import logging
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.linear_model import PoissonRegressor

from .extraccion import ClienteHTTP

BASE = "https://www.football-data.co.uk"

EUROPA = {
    "E0": ("Inglaterra", "Premier League"), "E1": ("Inglaterra", "Championship"),
    "E2": ("Inglaterra", "League One"), "E3": ("Inglaterra", "League Two"), "EC": ("Inglaterra", "National League"),
    "SC0": ("Escocia", "Premiership"), "SC1": ("Escocia", "Championship"), "SC2": ("Escocia", "League One"),
    "SC3": ("Escocia", "League Two"),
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
# Ligas que football-data.co.uk NO tiene (sus archivos devuelven otra liga): se arman desde ESPN
SOLO_ESPN = {"CHL": "Primera División", "COL": "Primera A", "BOL": "División Profesional", "PER": "Liga 1",
             "ECU": "LigaPro", "URU": "Primera División", "PAR": "Primera División", "VEN": "Liga FUTVE",
             "CRC": "Primera División", "KSA": "Saudi Pro League",
             "AUS": "A-League"}
NUEVAS.update({"BOL": "Bolivia", "PER": "Perú", "ECU": "Ecuador", "URU": "Uruguay", "PAR": "Paraguay", "VEN": "Venezuela",
               "CRC": "Costa Rica", "KSA": "Arabia Saudita", "AUS": "Australia"})
# País que tiene que venir en cada archivo "new/" de football-data (si no coincide, se descarta)
PAIS_ESPERADO = {"ARG": "Argentina", "BRA": "Brazil", "MEX": "Mexico", "USA": "USA", "JPN": "Japan", "CHN": "China",
                 "AUT": "Austria", "DNK": "Denmark", "FIN": "Finland", "IRL": "Ireland", "NOR": "Norway", "POL": "Poland",
                 "ROU": "Romania", "RUS": "Russia", "SWE": "Sweden", "SWZ": "Switzerland"}
# Nombre del país en los CSV de fixtures de ligas nuevas → código
PAIS_A_CODIGO = {"Argentina": "ARG", "Brazil": "BRA", "Mexico": "MEX", "USA": "USA", "Chile": "CHL",
                 "Colombia": "COL", "Japan": "JPN", "China": "CHN", "Austria": "AUT", "Denmark": "DNK",
                 "Finland": "FIN", "Ireland": "IRL", "Norway": "NOR", "Poland": "POL", "Romania": "ROU",
                 "Russia": "RUS", "Sweden": "SWE", "Switzerland": "SWZ"}

COLUMNAS = ["codigo", "pais", "liga", "temporada", "fecha", "local", "visitante", "goles_local", "goles_visitante",
            "xg_local", "xg_visitante", "tiros_local", "tiros_visitante", "al_arco_local", "al_arco_visitante",
            "cuota_local", "cuota_empate", "cuota_visitante",
            "corners_local", "corners_visitante", "amarillas_local", "amarillas_visitante", "rojas_local", "rojas_visitante",
            "ht_goles_local", "ht_goles_visitante", "faltas_local", "faltas_visitante", "arbitro"]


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
        "corners_local": _num(df, "HC"), "corners_visitante": _num(df, "AC"),
        "amarillas_local": _num(df, "HY"), "amarillas_visitante": _num(df, "AY"),
        "rojas_local": _num(df, "HR"), "rojas_visitante": _num(df, "AR"),
        "ht_goles_local": _num(df, "HTHG"), "ht_goles_visitante": _num(df, "HTAG"),
        "faltas_local": _num(df, "HF"), "faltas_visitante": _num(df, "AF"),
        "arbitro": df["Referee"].astype(str).str.strip().replace({"nan": None, "": None}) if "Referee" in df else None,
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


def desde_espn(espn: pd.DataFrame, codigo: str) -> pd.DataFrame:
    """Partidos de una liga a partir de lo bajado de ESPN (scripts/07_espn.py)."""
    e = espn[espn.codigo == codigo].copy()
    e["fecha"] = pd.to_datetime(e.fecha)
    e["pais"], e["liga"], e["temporada"] = NUEVAS.get(codigo, codigo), SOLO_ESPN.get(codigo, codigo), e.fecha.dt.year.astype(str)
    return e.reindex(columns=COLUMNAS).dropna(subset=["fecha", "goles_local", "goles_visitante"])


def descargar_nueva(codigo: str, desde: date | str = "2025-01-01", cliente: ClienteHTTP | None = None) -> pd.DataFrame:
    """Partidos de una liga 'nueva' (todas sus temporadas en un archivo), desde una fecha."""
    cli = cliente or _cliente()
    texto = cli.get_texto(f"{BASE}/new/{codigo}.csv", usar_cache=False)
    crudo = _leer_csv(texto)
    if codigo in PAIS_ESPERADO and "Country" in crudo and len(crudo) and not crudo["Country"].astype(str).str.strip().eq(PAIS_ESPERADO[codigo]).all():
        raise ValueError(f"{codigo}: el archivo trae otro país ({crudo['Country'].iloc[0]})")
    df = normalizar_nueva(crudo, codigo)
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
    # Goles de cada equipo por separado: probabilidad de que haga 1 o más, 2 o más, 3 o más
    p_local_1: float = 0.0
    p_local_2: float = 0.0
    p_local_3: float = 0.0
    p_visitante_1: float = 0.0
    p_visitante_2: float = 0.0
    p_visitante_3: float = 0.0
    extra: dict = field(default_factory=dict)  # hándicap, goles exactos, combinadas, primer tiempo


class ModeloPoisson:
    """Goles ~ Poisson(exp(ventaja_local + ataque_equipo − defensa_rival)).

    - vida_media_dias: cada cuántos días un partido pesa la mitad (decaimiento exponencial).
    - peso_xg: 0 = solo goles; 0.5 = mitad goles, mitad xG (si la liga tiene xG).
    - alpha: regularización; evita valores extremos en equipos con pocos partidos.
    """

    def __init__(self, vida_media_dias: float = 120, peso_xg: float = 0.5, alpha: float = 0.01,
                 localia_equipo: float = 0.0, cansancio: bool = False):
        self.vida_media = vida_media_dias
        self.peso_xg = peso_xg
        self.alpha = alpha
        # localia_equipo > 0: cada equipo tiene su propia ventaja de local (el número achica hacia la ventaja
        # general: más chico = más prudente). cansancio: pocos días de descanso cambian los goles esperados.
        self.localia_equipo = localia_equipo
        self.cansancio = cansancio

    @staticmethod
    def _descanso(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Días desde el partido anterior de cada equipo (en estos datos; copas no incluidas). Tope 14."""
        largo = pd.DataFrame({"i": np.r_[np.arange(len(p)), np.arange(len(p))], "lado": np.r_[np.zeros(len(p)), np.ones(len(p))],
                              "equipo": np.r_[p.local.to_numpy(), p.visitante.to_numpy()], "fecha": np.r_[p.fecha.to_numpy(), p.fecha.to_numpy()]})
        largo = largo.sort_values(["equipo", "fecha"])
        largo["dias"] = largo.groupby("equipo").fecha.diff().dt.days.fillna(14).clip(upper=14)
        largo = largo.sort_values(["lado", "i"])
        d = largo.dias.to_numpy()
        return d[:len(p)], d[len(p):]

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

        extra = (k if self.localia_equipo else 0) + (2 if self.cansancio else 0)
        X = np.zeros((2 * n, 2 * k + 1 + extra))
        il = p.local.map(idx).to_numpy()
        iv = p.visitante.map(idx).to_numpy()
        filas = np.arange(n)
        X[filas, il] = 1            # ataque local
        X[filas, k + iv] = -1       # defensa visitante
        X[filas, 2 * k] = 1         # ventaja de local
        X[n + filas, iv] = 1
        X[n + filas, k + il] = -1
        col = 2 * k + 1
        if self.localia_equipo:
            X[filas, col + il] = self.localia_equipo  # escalar la columna = regularizarla más fuerte
            col += k
        if self.cansancio:
            dl, dv = self._descanso(p)
            cl, cv = (dl <= 4).astype(float), (dv <= 4).astype(float)
            X[filas, col], X[filas, col + 1] = cl, cv          # el que ataca cansado / el que defiende cansado
            X[n + filas, col], X[n + filas, col + 1] = cv, cl
            ult = pd.concat([p[["local", "fecha"]].rename(columns={"local": "e"}), p[["visitante", "fecha"]].rename(columns={"visitante": "e"})])
            self.ultimo_ = ult.groupby("e").fecha.max()
        y = np.concatenate([objetivo(p.goles_local, p.xg_local), objetivo(p.goles_visitante, p.xg_visitante)])
        self.reg_ = PoissonRegressor(alpha=self.alpha, max_iter=1000).fit(X, y, sample_weight=np.concatenate([w, w]))
        c = self.reg_.coef_
        self.ataque_ = pd.Series(c[:k], index=self.equipos_)
        self.defensa_ = pd.Series(c[k:2 * k], index=self.equipos_)
        self.ventaja_local_ = float(np.exp(c[2 * k]))
        self.intercepto_ = float(self.reg_.intercept_)
        col = 2 * k + 1
        self.localia_ = pd.Series(0.0, index=self.equipos_)
        if self.localia_equipo:
            self.localia_ = pd.Series(c[col:col + k] * self.localia_equipo, index=self.equipos_)
            col += k
        self.cans_ = (float(c[col]), float(c[col + 1])) if self.cansancio else (0.0, 0.0)
        # Qué parte de los goles cae en el primer tiempo (si la liga trae el resultado al descanso)
        self.parte_1t_ = 0.45
        if "ht_goles_local" in p:
            h = p.dropna(subset=["ht_goles_local", "ht_goles_visitante"])
            tot = (h.goles_local + h.goles_visitante).sum()
            if len(h) >= 50 and tot > 0:
                self.parte_1t_ = float(np.clip((h.ht_goles_local + h.ht_goles_visitante).sum() / tot, 0.38, 0.5))
        # Ajuste de empates: el Poisson simple suele dar menos empates de los que hay
        # (la liga argentina es muy empatadora). Calibramos con la tasa real de la liga.
        self.factor_empate_ = 1.0
        reales = (p.goles_local == p.goles_visitante).to_numpy(dtype=float)
        pred = np.array([self._matriz(l, v)[1] for l, v in zip(p.local, p.visitante)])
        if pred.sum() > 0:
            self.factor_empate_ = float(np.clip(np.average(reales, weights=w) / np.average(pred, weights=w), 0.8, 1.5))
        return self

    def _matriz(self, local, visitante, max_goles=10, fecha=None):
        ll, lv = self.lambdas(local, visitante, fecha)
        g = np.arange(max_goles + 1)
        m = np.outer(poisson.pmf(g, ll), poisson.pmf(g, lv))
        return m / m.sum(), float(np.trace(m) / m.sum()), ll, lv

    def lambdas(self, local: str, visitante: str, fecha=None) -> tuple[float, float]:
        a = self.ataque_.get(local, 0.0)
        d = self.defensa_.get(local, 0.0)
        av = self.ataque_.get(visitante, 0.0)
        dv = self.defensa_.get(visitante, 0.0)
        h = np.log(self.ventaja_local_) + getattr(self, "localia_", pd.Series(dtype=float)).get(local, 0.0)
        xl = xv = 0.0
        if self.cansancio and fecha is not None and hasattr(self, "ultimo_"):
            f = pd.Timestamp(fecha)
            tl = float((f - self.ultimo_.get(local, f - pd.Timedelta(days=14))).days <= 4)
            tv = float((f - self.ultimo_.get(visitante, f - pd.Timedelta(days=14))).days <= 4)
            ca, cd = self.cans_
            xl, xv = ca * tl + cd * tv, ca * tv + cd * tl
        return (float(np.exp(self.intercepto_ + h + a - dv + xl)), float(np.exp(self.intercepto_ + av - d + xv)))

    def predecir(self, local: str, visitante: str, max_goles: int = 10, fecha=None) -> Prediccion:
        m, _, ll, lv = self._matriz(local, visitante, max_goles, fecha)
        m[np.diag_indices_from(m)] *= getattr(self, "factor_empate_", 1.0)
        m /= m.sum()
        g = np.arange(max_goles + 1)
        i, j = np.unravel_index(m.argmax(), m.shape)
        tot = np.add.outer(g, g)
        dif = np.subtract.outer(g, g)  # goles local - goles visitante
        orden = np.dstack(np.unravel_index(np.argsort(-m, axis=None)[:3], m.shape))[0]
        extra = self._mercados(m, tot, dif, ll, lv)
        top = " · ".join(f"{a}-{b} {m[a, b]:.0%}" for a, b in orden)
        return Prediccion(float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum()),
                          ll, lv, float(m[tot > 2.5].sum()), f"{i}-{j}",
                          p_over_15=float(m[tot > 1.5].sum()), p_over_35=float(m[tot > 3.5].sum()),
                          p_ambos_marcan=float(m[1:, 1:].sum()), p_valla_local=float(m[:, 0].sum()),
                          p_valla_visitante=float(m[0, :].sum()), p_local_por_2=float(m[dif >= 2].sum()),
                          p_visitante_por_2=float(m[dif <= -2].sum()), top_marcadores=top,
                          p_local_1=float(m[1:, :].sum()), p_local_2=float(m[2:, :].sum()), p_local_3=float(m[3:, :].sum()),
                          p_visitante_1=float(m[:, 1:].sum()), p_visitante_2=float(m[:, 2:].sum()), p_visitante_3=float(m[:, 3:].sum()),
                          extra=extra)

    def _mercados(self, m, tot, dif, ll, lv) -> dict:
        S = lambda mask: round(float(m[mask].sum()), 4)
        ambos = np.zeros_like(m, dtype=bool); ambos[1:, 1:] = True
        e = {
            # Hándicap (diferencia de gol): -1,5 = ganar por 2+; +1,5 = no perder por 2+. Asiático -1: gana por 1 = devuelve
            "p_dif_1": S(dif == 1), "p_dif_m1": S(dif == -1),
            "p_hcp_local_m15": S(dif >= 2), "p_hcp_local_p15": S(dif >= -1),
            "p_hcp_visitante_m15": S(dif <= -2), "p_hcp_visitante_p15": S(dif <= 1),
            # Goles exactos
            **{f"p_tot_{k}": S(tot == k) for k in range(4)}, "p_tot_4mas": S(tot >= 4),
            # Combinadas
            "p_1_over15": S((dif > 0) & (tot > 1.5)), "p_2_over15": S((dif < 0) & (tot > 1.5)),
            "p_1_ambos": S((dif > 0) & ambos), "p_2_ambos": S((dif < 0) & ambos),
            "p_1x_under35": S((dif >= 0) & (tot < 3.5)), "p_x2_under35": S((dif <= 0) & (tot < 3.5)),
        }
        # Primer tiempo: cada tiempo es un Poisson con su parte de los goles esperados (independientes)
        r = getattr(self, "parte_1t_", 0.45)
        g = np.arange(8)
        m1 = np.outer(poisson.pmf(g, r * ll), poisson.pmf(g, r * lv)); m1 /= m1.sum()
        m2 = np.outer(poisson.pmf(g, (1 - r) * ll), poisson.pmf(g, (1 - r) * lv)); m2 /= m2.sum()
        d1 = np.subtract.outer(g, g)
        res = lambda d: np.where(d > 0, 0, np.where(d == 0, 1, 2))
        ht = res(d1)
        # descanso/final: sumo el segundo tiempo a cada resultado del primero
        hf = np.zeros((3, 3))
        dist2 = {}
        for a in range(-7, 8):
            dist2[a] = float(m2[d1 == a].sum())
        for i in range(3):
            pd1 = {a: float(m1[(d1 == a) & (ht == i)].sum()) for a in range(-7, 8)}
            for a, pa in pd1.items():
                if pa == 0:
                    continue
                for b, pb in dist2.items():
                    hf[i, res(np.array(a + b))] += pa * pb
        nombres = ["1", "X", "2"]
        e.update({f"p_ht_{nombres[i]}": round(float(m1[ht == i].sum()), 4) for i in range(3)})
        e.update({f"p_htft_{nombres[i]}{nombres[j]}": round(float(hf[i, j]), 4) for i in range(3) for j in range(3)})
        e["p_gol_ambos_tiempos"] = round(float((1 - m1[0, 0]) * (1 - m2[0, 0])), 4)
        e["p_ht_over05"] = round(float(1 - m1[0, 0]), 4)
        return e

    def ranking(self) -> pd.DataFrame:
        """Fuerza de cada equipo: ataque y defensa en goles esperados contra un rival promedio."""
        base = np.exp(self.intercepto_)
        r = pd.DataFrame({"equipo": self.equipos_,
                          "ataque": base * np.exp(self.ataque_.values) * np.sqrt(self.ventaja_local_),
                          "defensa": base * np.exp(-self.defensa_.values) * np.sqrt(self.ventaja_local_)})
        r["balance"] = r.ataque - r.defensa
        return r.sort_values("balance", ascending=False).reset_index(drop=True)


def _norm_equipo(t: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFD", str(t)).encode("ascii", "ignore").decode().lower()
    for x in (".", "-", "'", " fc", "fc ", " cf", "club ", " de ", "atletico", "atl "):
        t = t.replace(x, " ")
    return " ".join(t.split())


def clave_arbitro(nombre) -> str | None:
    """Misma clave para el mismo árbitro en todas las fuentes: 'M Oliver', 'Michael Oliver' y 'Oliver, Michael' → 'm oliver'."""
    import unicodedata
    if nombre is None or (isinstance(nombre, float) and np.isnan(nombre)):
        return None
    t = unicodedata.normalize("NFD", str(nombre)).encode("ascii", "ignore").decode().lower().strip()
    t = t.split("(")[0].strip()
    if "," in t:
        ap, no = t.split(",", 1)
        t = f"{no.strip()} {ap.strip()}"
    partes = [x for x in t.replace(".", " ").split() if x]
    if not partes:
        return None
    return partes[-1] if len(partes) == 1 else f"{partes[0][0]} {partes[-1]}"


def _emparejar(p: pd.DataFrame, r, con_marcador: bool = True):
    """Índice del partido de `p` que corresponde a la fila `r` de otra fuente (o None)."""
    from difflib import SequenceMatcher
    c = p[(p.codigo == r.codigo) & ((p.fecha - r.fecha).abs() <= pd.Timedelta(days=1))]
    if con_marcador:
        c = c[(c.goles_local == r.goles_local) & (c.goles_visitante == r.goles_visitante)]
    if not len(c):
        return None
    nl, nv = _norm_equipo(r.local), _norm_equipo(r.visitante)
    puntaje = c.apply(lambda x: SequenceMatcher(None, _norm_equipo(x.local), nl).ratio()
                      + SequenceMatcher(None, _norm_equipo(x.visitante), nv).ratio(), axis=1)
    if puntaje.max() < (1.0 if con_marcador else 1.3):  # muy distintos: mejor no adivinar
        return None
    return puntaje.idxmax()


def agregar_estadisticas_api(partidos: pd.DataFrame, api: pd.DataFrame, fuente: str = "API-Football") -> pd.DataFrame:
    """Completa lo que les falta a los partidos (córners, tarjetas, faltas, remates, xG, árbitro) con otra fuente.

    Los nombres de equipos no coinciden entre fuentes, así que se emparejan por liga, fecha (±1 día) y
    marcador, eligiendo el par de nombres más parecido. Nunca pisa un dato que ya está.
    """
    if api is None or not len(api):
        return partidos
    p = partidos.copy()
    api = api.copy()
    api["fecha"] = pd.to_datetime(api.fecha)
    for c in ("goles_local", "goles_visitante"):
        api[c] = pd.to_numeric(api[c], errors="coerce")
    api = api.dropna(subset=["goles_local", "goles_visitante"])
    cols = [c for c in api.columns if (c.endswith(("_local", "_visitante")) and not c.startswith("goles")) or c == "arbitro"]
    for c in cols:
        if c not in p.columns:
            p[c] = None if c == "arbitro" else np.nan
    if "arbitro" in p.columns:
        p["arbitro"] = p["arbitro"].astype(object)
    usados = 0
    for _, r in api[api.codigo.isin(p.codigo.unique())].iterrows():
        i = _emparejar(p, r)
        if i is None:
            continue
        for col in cols:
            if pd.isna(p.at[i, col]) and pd.notna(r[col]):
                p.at[i, col] = r[col] if col == "arbitro" else float(r[col])
        usados += 1
    logging.getLogger(__name__).info("%s: datos agregados a %d partidos", fuente, usados)
    return p


def completar_resultados(partidos: pd.DataFrame, espn: pd.DataFrame) -> pd.DataFrame:
    """Suma desde ESPN los resultados que football-data todavía no publicó.

    Los nombres de equipos se traducen con lo aprendido de los partidos que están en las dos fuentes.
    Solo agrega partidos recientes cuyos dos equipos ya se conocen; ante la duda, no agrega.
    """
    if espn is None or not len(espn):
        return partidos
    e = espn.copy()
    e["fecha"] = pd.to_datetime(e.fecha)
    for c in ("goles_local", "goles_visitante"):
        e[c] = pd.to_numeric(e[c], errors="coerce")
    e = e.dropna(subset=["fecha", "goles_local", "goles_visitante"])
    nuevos = []
    for cod, p in partidos[~partidos.codigo.isin(list(SOLO_ESPN))].groupby("codigo"):
        ec = e[e.codigo == cod]
        votos: dict = {}
        for _, r in ec[ec.fecha >= p.fecha.min() - pd.Timedelta(days=1)].iterrows():
            i = _emparejar(p, r)
            if i is None:
                continue
            for lado in ("local", "visitante"):
                v = votos.setdefault(r[lado], {})
                v[p.at[i, lado]] = v.get(p.at[i, lado], 0) + 1
        nombres = {}
        for n, v in votos.items():
            mejor = max(v, key=v.get)
            if v[mejor] >= 3 and v[mejor] >= 0.8 * sum(v.values()):
                nombres[n] = mejor
        ultimo = p.loc[p.fecha.idxmax()]
        anual = str(ultimo.temporada) == str(ultimo.fecha.year)  # temporada de año calendario
        ya = [(x.local, x.visitante, x.fecha) for x in p[p.fecha >= ultimo.fecha - pd.Timedelta(days=10)].itertuples()]
        for _, r in ec[ec.fecha >= ultimo.fecha - pd.Timedelta(days=3)].sort_values("fecha").iterrows():
            l, v = nombres.get(r.local), nombres.get(r.visitante)
            if l is None or v is None or any(a == l and b == v and abs((f - r.fecha).days) <= 3 for a, b, f in ya):
                continue
            fila = {c: r[c] for c in COLUMNAS if c in r.index and pd.notna(r[c])}
            fila.update(codigo=cod, pais=ultimo.pais, liga=ultimo.liga, local=l, visitante=v,
                        temporada=str(r.fecha.year) if anual else ultimo.temporada)
            nuevos.append(fila)
            ya.append((l, v, r.fecha))
    if not nuevos:
        return partidos
    logging.getLogger(__name__).info("ESPN: %d resultados que faltaban", len(nuevos))
    return pd.concat([partidos, pd.DataFrame(nuevos)], ignore_index=True)


def asignar_arbitro(proximos: pd.DataFrame, arbitros: pd.DataFrame) -> pd.DataFrame:
    """Pone el árbitro designado a los próximos partidos (sin marcador: por liga, fecha y nombres)."""
    px = proximos.copy()
    px["arbitro"] = px.get("arbitro", pd.Series(None, index=px.index, dtype=object))
    if arbitros is None or not len(arbitros):
        return px
    a = arbitros.dropna(subset=["arbitro"]).copy()
    a["fecha"] = pd.to_datetime(a.fecha)
    for _, r in a.iterrows():
        i = _emparejar(px, r, con_marcador=False)
        if i is not None and pd.isna(px.at[i, "arbitro"]):
            px.at[i, "arbitro"] = r.arbitro
    return px


# ----------------------------------------------------------------------------------------------
# Córners, tarjetas y remates
# ----------------------------------------------------------------------------------------------
STATS = {  # nombre: (columna local, columna visitante)
    "corners": ("corners_local", "corners_visitante"),
    "tarjetas": (None, None),  # amarillas + rojas
    "tiros": ("tiros_local", "tiros_visitante"),
    "al_arco": ("al_arco_local", "al_arco_visitante"),
    "faltas": ("faltas_local", "faltas_visitante"),
}


def _stat(p: pd.DataFrame, nombre: str) -> tuple[pd.Series, pd.Series]:
    if nombre == "tarjetas":
        return (p.amarillas_local + p.rojas_local.fillna(0)), (p.amarillas_visitante + p.rojas_visitante.fillna(0))
    a, b = STATS[nombre]
    return p[a], p[b]


class ModeloEstadisticas:
    """Córners, tarjetas y remates esperados de cada equipo.

    Para cada estadística: lo que produce el local = promedio de la liga de local x cuánto produce ese equipo
    x cuánto le conceden al rival (los dos relativos al promedio, con pocos partidos se tira hacia 1).
    Pesan más los partidos recientes. Para las probabilidades se usa una binomial negativa, porque córners y
    tarjetas varían más que los goles.
    """

    def __init__(self, vida_media_dias: float = 120, previa: float = 6, usar_arbitro: bool = True, previa_arbitro: float = 10):
        self.vida_media = vida_media_dias
        self.previa = previa
        self.usar_arbitro = usar_arbitro
        self.previa_arbitro = previa_arbitro  # partidos "neutros" que se suman a cada árbitro (prudencia)

    def fit(self, partidos: pd.DataFrame, hasta: pd.Timestamp | None = None):
        p = partidos.reindex(columns=list(dict.fromkeys([*partidos.columns, *COLUMNAS])))
        ref = hasta if hasta is not None else p.fecha.max()
        self.f_, self.c_, self.media_, self.disp_ = {}, {}, {}, {}
        for nombre in STATS:
            sl, sv = _stat(p, nombre)
            ok = sl.notna() & sv.notna()
            if ok.sum() < 30:
                continue
            q = p[ok]
            sl, sv = sl[ok].to_numpy(float), sv[ok].to_numpy(float)
            w = 0.5 ** ((ref - q.fecha).dt.days.clip(lower=0).to_numpy() / self.vida_media)
            ml, mv = np.average(sl, weights=w), np.average(sv, weights=w)
            largo = pd.DataFrame({"equipo": np.r_[q.local, q.visitante], "w": np.r_[w, w],
                                  "hace": np.r_[sl / ml, sv / mv], "recibe": np.r_[sv / mv, sl / ml]})
            g = largo.assign(wh=largo.w * largo.hace, wr=largo.w * largo.recibe).groupby("equipo")[["w", "wh", "wr"]].sum()
            k = self.previa * w.mean()
            self.f_[nombre] = (g.wh + k) / (g.w + k)
            self.c_[nombre] = (g.wr + k) / (g.w + k)
            self.media_[nombre] = (ml, mv)
            # Dispersión del total: varianza de lo observado respecto de lo esperado (1 = Poisson)
            el = ml * self.f_[nombre].reindex(q.local).to_numpy() * self.c_[nombre].reindex(q.visitante).to_numpy()
            ev = mv * self.f_[nombre].reindex(q.visitante).to_numpy() * self.c_[nombre].reindex(q.local).to_numpy()
            tot, esp = sl + sv, el + ev
            self.disp_[nombre] = float(np.clip(np.average((tot - esp) ** 2, weights=w) / np.average(esp, weights=w), 1.0, 3.0))
            # Árbitro: cuánto se aparta lo que pasó en sus partidos de lo esperado por los equipos
            if nombre in ("tarjetas", "faltas") and self.usar_arbitro and "arbitro" in q:
                d = pd.DataFrame({"arb": q.arbitro.map(clave_arbitro).to_numpy(), "obs": tot * w, "esp": esp * w, "n": w}).dropna(subset=["arb"])
                d = d[d.arb.astype(str).str.strip().ne("")]
                if len(d):
                    g2 = d.groupby("arb")[["obs", "esp", "n"]].sum()
                    m = float(np.average(esp, weights=w))
                    k = self.previa_arbitro * w.mean()
                    self.arb_ = getattr(self, "arb_", {})
                    self.arb_[nombre] = pd.DataFrame({"factor": (g2.obs + k * m) / (g2.esp + k * m), "partidos": d.groupby("arb").size()})
        return self

    def factor_arbitro(self, nombre: str, arbitro) -> tuple[float, int]:
        t = getattr(self, "arb_", {}).get(nombre)
        k = clave_arbitro(arbitro)
        if t is None or k is None or k not in t.index:
            return 1.0, 0
        return float(t.at[k, "factor"]), int(t.at[k, "partidos"])

    def esperado(self, nombre: str, local: str, visitante: str, arbitro=None) -> tuple[float, float] | None:
        if nombre not in self.media_:
            return None
        ml, mv = self.media_[nombre]
        f, c = self.f_[nombre], self.c_[nombre]
        usar = self.usar_arbitro if isinstance(self.usar_arbitro, bool) else nombre in self.usar_arbitro
        fa = self.factor_arbitro(nombre, arbitro)[0] if usar else 1.0
        return (ml * f.get(local, 1.0) * c.get(visitante, 1.0) * fa, mv * f.get(visitante, 1.0) * c.get(local, 1.0) * fa)

    def _pmf(self, nombre: str, media: float, k: np.ndarray) -> np.ndarray:
        r = self.disp_[nombre]
        return poisson.pmf(k, media) if r <= 1.01 else nbinom.pmf(k, media / (r - 1), 1 / r)

    def _p_mas_de(self, nombre: str, media: float, linea: float) -> float:
        r = self.disp_[nombre]
        k = int(np.floor(linea))
        if r <= 1.01:
            return float(poisson.sf(k, media))
        n = media / (r - 1)
        return float(nbinom.sf(k, n, 1 / r))

    def _por_equipo(self, nombre: str, e: tuple[float, float], lineas) -> dict:
        """p_<stat>_<local|visitante>_<línea sin coma>: probabilidad de que ese equipo supere la línea."""
        return {f"p_{nombre}_{lado}_{str(x).replace('.', '')}": round(self._p_mas_de(nombre, media, x), 3)
                for lado, media in (("local", e[0]), ("visitante", e[1])) for x in lineas}

    def predecir(self, local: str, visitante: str, arbitro=None) -> dict:
        out = {}
        if arbitro is not None and not (isinstance(arbitro, float) and np.isnan(arbitro)):
            out["arbitro"] = arbitro
            for n in ("tarjetas", "faltas"):
                fa, np_ = self.factor_arbitro(n, arbitro)
                if np_:
                    out[f"arbitro_{n}_factor"], out[f"arbitro_{n}_partidos"] = round(fa, 3), np_
        e = self.esperado("corners", local, visitante)
        if e:
            t = e[0] + e[1]
            out.update({"corners_local_esp": round(e[0], 2), "corners_visitante_esp": round(e[1], 2), "corners_esp": round(t, 2),
                        **{f"p_corners_{str(x).replace('.', '')}": round(self._p_mas_de("corners", t, x), 3) for x in (7.5, 8.5, 9.5, 10.5, 11.5)}})
            # Quién saca más córners (cada equipo por separado, Poisson)
            a, b = poisson.pmf(np.arange(30), e[0]), poisson.pmf(np.arange(30), e[1])
            m = np.outer(a, b)
            out.update({"p_mas_corners_local": round(float(np.tril(m, -1).sum()), 3),
                        "p_mas_corners_visitante": round(float(np.triu(m, 1).sum()), 3)})
            out.update(self._por_equipo("corners", e, (2.5, 3.5, 4.5, 5.5, 6.5)))
            # Hándicap de córners: diferencia entre los dos equipos (cada uno binomial negativa)
            k = np.arange(31)
            pl, pv = self._pmf("corners", e[0], k), self._pmf("corners", e[1], k)
            d = np.subtract.outer(k, k)
            mm = np.outer(pl, pv); mm /= mm.sum()
            for h in (1.5, 2.5):
                c = str(h).replace(".", "")
                out[f"p_hcp_corners_local_m{c}"] = round(float(mm[d > h].sum()), 3)
                out[f"p_hcp_corners_visitante_m{c}"] = round(float(mm[-d > h].sum()), 3)
        e = self.esperado("tarjetas", local, visitante, arbitro)
        if e:
            t = e[0] + e[1]
            out.update({"tarjetas_local_esp": round(e[0], 2), "tarjetas_visitante_esp": round(e[1], 2), "tarjetas_esp": round(t, 2),
                        **{f"p_tarjetas_{str(x).replace('.', '')}": round(self._p_mas_de("tarjetas", t, x), 3) for x in (2.5, 3.5, 4.5, 5.5)}})
            out.update(self._por_equipo("tarjetas", e, (0.5, 1.5, 2.5, 3.5)))
        e = self.esperado("faltas", local, visitante, arbitro)
        if e:
            t = e[0] + e[1]
            out.update({"faltas_local_esp": round(e[0], 1), "faltas_visitante_esp": round(e[1], 1), "faltas_esp": round(t, 1),
                        **{f"p_faltas_{str(x).replace('.', '')}": round(self._p_mas_de("faltas", t, x), 3) for x in (20.5, 22.5, 24.5, 26.5)}})
            out.update(self._por_equipo("faltas", e, (9.5, 11.5, 13.5, 15.5)))
        for nombre in ("tiros", "al_arco"):
            e = self.esperado(nombre, local, visitante)
            if e:
                out.update({f"{nombre}_local_esp": round(e[0], 1), f"{nombre}_visitante_esp": round(e[1], 1)})
                out.update(self._por_equipo(nombre, e, (2.5, 3.5, 4.5, 5.5) if nombre == "al_arco" else (8.5, 10.5, 12.5, 14.5)))
        return out

    def ranking(self) -> pd.DataFrame:
        """Promedios por partido de cada equipo contra un rival medio (local y visitante promediados)."""
        filas = {}
        for nombre in self.media_:
            m = sum(self.media_[nombre]) / 2
            filas[f"{nombre}_favor"] = self.f_[nombre] * m
            filas[f"{nombre}_contra"] = self.c_[nombre] * m
        return pd.DataFrame(filas).round(2).rename_axis("equipo").reset_index() if filas else pd.DataFrame()


def consejo_prode(p_l: float, p_e: float, p_v: float) -> dict:
    """1X2 más probable y la mejor doble oportunidad, con un aviso si el partido es parejo."""
    uno = max([("1", p_l), ("X", p_e), ("2", p_v)], key=lambda t: t[1])
    doble = max([("1X", p_l + p_e), ("X2", p_e + p_v), ("12", p_l + p_v)], key=lambda t: t[1])
    confianza = "alta" if uno[1] >= 0.55 else ("media" if uno[1] >= 0.45 else "baja (partido parejo)")
    return {"1x2": uno[0], "p_1x2": round(uno[1], 3), "doble": doble[0], "p_doble": round(doble[1], 3),
            "confianza": confianza}


def predecir_partidos(modelo: ModeloPoisson, proximos: pd.DataFrame, stats: ModeloEstadisticas | None = None) -> pd.DataFrame:
    filas = []
    for r in proximos.itertuples():
        pr = modelo.predecir(r.local, r.visitante, fecha=r.fecha)
        fila = {"fecha": r.fecha, "hora": getattr(r, "hora", ""), "inicio": getattr(r, "inicio", r.fecha),
                "local": r.local, "visitante": r.visitante,
                "p_local": pr.p_local, "p_empate": pr.p_empate, "p_visitante": pr.p_visitante,
                "goles_esp_local": pr.goles_esp_local, "goles_esp_visitante": pr.goles_esp_visitante,
                "p_over_25": pr.p_over_25, "marcador_probable": pr.marcador_probable,
                "p_over_15": pr.p_over_15, "p_over_35": pr.p_over_35, "p_ambos_marcan": pr.p_ambos_marcan,
                "p_valla_local": pr.p_valla_local, "p_valla_visitante": pr.p_valla_visitante,
                "p_local_por_2": pr.p_local_por_2, "p_visitante_por_2": pr.p_visitante_por_2,
                "top_marcadores": pr.top_marcadores,
                **{f"p_{lado}_{n}": getattr(pr, f"p_{lado}_{n}") for lado in ("local", "visitante") for n in (1, 2, 3)},
                "equipo_nuevo": r.local not in modelo.ataque_.index or r.visitante not in modelo.ataque_.index,
                **consejo_prode(pr.p_local, pr.p_empate, pr.p_visitante)}
        cuotas = [getattr(r, c, np.nan) for c in ("cuota_local", "cuota_empate", "cuota_visitante")]
        if all(pd.notna(cuotas)):
            m = prob_mercado(*cuotas)
            fila.update({"mercado_local": m[0], "mercado_empate": m[1], "mercado_visitante": m[2],
                         "cuota_local": cuotas[0], "cuota_empate": cuotas[1], "cuota_visitante": cuotas[2]})
        fila.update(pr.extra)
        if stats is not None:
            arb = getattr(r, "arbitro", None)
            fila.update(stats.predecir(r.local, r.visitante, arb))
            if arb is not None and getattr(stats, "arb_", None) and stats.usar_arbitro is True:  # para medir si el árbitro ayuda
                stats.usar_arbitro = False
                sin = stats.predecir(r.local, r.visitante)
                stats.usar_arbitro = True
                for k in ("p_tarjetas_45", "p_faltas_225"):
                    if k in sin:
                        fila[k + "_sinarb"] = sin[k]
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
            st = ModeloEstadisticas().fit(historia, hasta=corte)
            pr = predecir_partidos(m, semana, st)
            for c in ("corners", "tarjetas", "faltas"):
                if f"{c}_esp" in pr:
                    a, b = _stat(semana.reindex(columns=list(dict.fromkeys([*semana.columns, *COLUMNAS]))), c)
                    pr[f"{c}_real"] = (a + b).values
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
    if "mercado_local" in bt and bt.mercado_local.notna().any():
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
    # Córners (+9,5) y tarjetas (+4,5): acierto eligiendo el lado más probable
    for c, col, linea in (("tarjetas", "p_tarjetas_45", 4.5), ("faltas", "p_faltas_225", 22.5)):
        if f"{col}_sinarb" in bt and f"{c}_real" in bt:
            d = bt[[col, f"{col}_sinarb", f"{c}_real"]].dropna()
            if len(d) >= 20:
                real = (d[f"{c}_real"] > linea).to_numpy()
                out.update({f"arbitro_{c}_partidos": int(len(d)),
                            f"arbitro_{c}_brier_con": round(float(((d[col].to_numpy() - real) ** 2).mean()), 4),
                            f"arbitro_{c}_brier_sin": round(float(((d[f"{col}_sinarb"].to_numpy() - real) ** 2).mean()), 4)})
    for c, col in (("corners", "p_corners_95"), ("tarjetas", "p_tarjetas_45")):
        if col in bt and f"{c}_real" in bt:
            d = bt[[col, f"{c}_real"]].dropna()
            if len(d) >= 20:
                linea = 9.5 if c == "corners" else 4.5
                real = (d[f"{c}_real"] > linea).to_numpy()
                out.update({f"partidos_{c}": int(len(d)),
                            f"acierto_{c}": round(float(((d[col] > 0.5).to_numpy() == real).mean()), 3),
                            f"base_{c}": round(float(max(real.mean(), 1 - real.mean())), 3),
                            f"brier_{c}": round(float(((d[col].to_numpy() - real) ** 2).mean()), 4)})
    return out
