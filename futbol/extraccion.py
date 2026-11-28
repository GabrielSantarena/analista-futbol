"""Módulos 3 y 4 del curso: obtención de datos y extracción sin bloqueos.

- ClienteHTTP: headers realistas, pausas aleatorias, reintentos con backoff
  exponencial (403/429/5xx), timeout, logging a archivo y caché en disco para no
  repetir pedidos.
- StatsBomb: lee el repositorio oficial de Open Data (JSON) con el cliente.
- fbref_tabla / understat_liga: scraping de FBref y Understat. Respetá sus
  términos de uso: pocas peticiones, con pausas, solo para uso personal.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from io import StringIO
from pathlib import Path

import requests

log = logging.getLogger("futbol.extraccion")

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0",
]


def configurar_logging(archivo: str | Path = "errores_extraccion.log", nivel=logging.INFO):
    """Logs a consola y a archivo (módulo 4: registrar fallos para analizarlos)."""
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")
    raiz = logging.getLogger("futbol")
    raiz.setLevel(nivel)
    if not raiz.handlers:
        fh = logging.FileHandler(archivo, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        raiz.addHandler(fh)
        raiz.addHandler(sh)
    return raiz


class ClienteHTTP:
    """Cliente HTTP prolijo para scraping y descargas.

    Ejemplo:
        cli = ClienteHTTP(cache_dir="cache", pausa=(1, 3))
        html = cli.get_texto("https://fbref.com/en/comps/9/stats/Premier-League-Stats")
    """

    REINTENTABLES = {403, 408, 429, 500, 502, 503, 504}

    def __init__(self, cache_dir: str | Path | None = "cache", pausa=(1.0, 3.0), max_reintentos=5,
                 timeout=30, referer: str | None = None, idioma="es-AR,es;q=0.9,en;q=0.8"):
        self.sesion = requests.Session()
        self.pausa = pausa
        self.max_reintentos = max_reintentos
        self.timeout = timeout
        self.referer = referer
        self.idioma = idioma
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ultimo = 0.0

    # --- caché ---------------------------------------------------------
    def _ruta_cache(self, url: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".cache")

    # --- núcleo --------------------------------------------------------
    def _headers(self):
        h = {"User-Agent": random.choice(USER_AGENTS), "Accept-Language": self.idioma,
             "Accept": "text/html,application/json;q=0.9,*/*;q=0.8"}
        if self.referer:
            h["Referer"] = self.referer
        return h

    def _esperar(self):
        """Pausa aleatoria entre pedidos para no parecer un bot ni saturar el servidor."""
        if not self.pausa:
            return
        espera = random.uniform(*self.pausa) - (time.time() - self._ultimo)
        if espera > 0:
            time.sleep(espera)

    def get_bytes(self, url: str, usar_cache=True) -> bytes:
        ruta = self._ruta_cache(url)
        if usar_cache and ruta and ruta.exists():
            return ruta.read_bytes()

        demora = 2.0
        for intento in range(1, self.max_reintentos + 1):
            self._esperar()
            try:
                r = self.sesion.get(url, headers=self._headers(), timeout=self.timeout)
                self._ultimo = time.time()
                if r.status_code in self.REINTENTABLES:
                    # 429 suele traer Retry-After: lo respetamos
                    retry_after = r.headers.get("Retry-After")
                    espera = float(retry_after) if retry_after and retry_after.isdigit() else demora
                    log.warning("HTTP %s en %s (intento %d/%d), espero %.0fs",
                                r.status_code, url, intento, self.max_reintentos, espera)
                    time.sleep(espera)
                    demora *= 2  # backoff exponencial
                    continue
                r.raise_for_status()
                if ruta:
                    ruta.write_bytes(r.content)
                return r.content
            except (requests.ConnectionError, requests.Timeout) as e:
                log.warning("Error de red en %s (intento %d/%d): %s", url, intento, self.max_reintentos, e)
                time.sleep(demora)
                demora *= 2
            except requests.HTTPError as e:
                log.error("Error HTTP no reintentable en %s: %s", url, e)
                raise
        log.error("No se pudo obtener %s después de %d intentos", url, self.max_reintentos)
        raise RuntimeError(f"No se pudo obtener {url}")

    def get_texto(self, url: str, **kw) -> str:
        return self.get_bytes(url, **kw).decode("utf-8", errors="replace")

    def get_json(self, url: str, **kw):
        return json.loads(self.get_bytes(url, **kw))


# ---------------------------------------------------------------------------
# StatsBomb Open Data (módulo 3)
# ---------------------------------------------------------------------------
class StatsBomb:
    """Acceso al repositorio oficial https://github.com/statsbomb/open-data.

    Datos de eventos con ubicación (x 0-120, y 0-80). Licencia: uso no comercial
    con atribución a StatsBomb.
    """

    BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

    def __init__(self, cliente: ClienteHTTP | None = None):
        # GitHub no bloquea: sin pausa, pero con caché y reintentos
        self.cli = cliente or ClienteHTTP(cache_dir="cache/statsbomb", pausa=None)

    def competiciones(self):
        import pandas as pd
        return pd.DataFrame(self.cli.get_json(f"{self.BASE}/competitions.json"))

    def partidos(self, competition_id: int, season_id: int):
        import pandas as pd
        data = self.cli.get_json(f"{self.BASE}/matches/{competition_id}/{season_id}.json")
        return pd.json_normalize(data, sep=".")

    def eventos_crudos(self, match_id: int) -> list[dict]:
        return self.cli.get_json(f"{self.BASE}/events/{match_id}.json")

    def eventos(self, match_id: int):
        """Eventos como DataFrame plano (pd.json_normalize)."""
        import pandas as pd
        return pd.json_normalize(self.eventos_crudos(match_id), sep=".")

    def alineaciones(self, match_id: int) -> list[dict]:
        return self.cli.get_json(f"{self.BASE}/lineups/{match_id}.json")


# ---------------------------------------------------------------------------
# FBref y Understat (módulo 3) — scraping respetuoso
# ---------------------------------------------------------------------------
def fbref_tabla(url: str, tabla_id: str | None = None, cliente: ClienteHTTP | None = None):
    """Lee una tabla de FBref como DataFrame.

    Desde el 20/01/2026 FBref solo publica estadísticas básicas (Opta le retiró las avanzadas):
    ya no hay xG ni pases progresivos. Para xG actual usá understat_liga o futbol.ligas.

    FBref esconde varias tablas dentro de comentarios HTML: los sacamos antes de
    parsear. Limitan a ~10 pedidos por minuto, por eso la pausa por defecto es de 6-9 s.

    Ejemplo:
        df = fbref_tabla("https://fbref.com/en/comps/9/shooting/Premier-League-Stats",
                         tabla_id="stats_shooting")
    """
    import pandas as pd
    cli = cliente or ClienteHTTP(cache_dir="cache/fbref", pausa=(6, 9), referer="https://fbref.com/")
    html = cli.get_texto(url)
    html = html.replace("<!--", "").replace("-->", "")
    tablas = pd.read_html(StringIO(html), attrs={"id": tabla_id} if tabla_id else None)
    df = tablas[0]
    if isinstance(df.columns, pd.MultiIndex):  # FBref usa encabezados de 2 niveles
        df.columns = ["_".join(c for c in col if not c.startswith("Unnamed")).strip("_") for col in df.columns]
    # Filas repetidas de encabezado en medio de la tabla
    primera = df.columns[0]
    df = df[df[primera] != primera].reset_index(drop=True)
    return df


def understat_liga(liga: str = "EPL", temporada: int = 2025, cliente: ClienteHTTP | None = None):
    """Jugadores, equipos y partidos de una liga en Understat (xG propio de Understat).

    Ligas: EPL, La_liga, Bundesliga, Serie_A, Ligue_1, RFPL. Temporada = año de inicio (2025 = 2025/26).
    Understat sirve los datos desde /getLeagueData/<liga>/<temporada> (JSON). Las versiones viejas
    del sitio los incrustaban en el HTML: si el endpoint falla, se prueba ese formato.
    Devuelve (jugadores_df, partidos_df, equipos_df).
    """
    import pandas as pd
    cli = cliente or ClienteHTTP(cache_dir="cache/understat", pausa=(2, 4), referer=f"https://understat.com/league/{liga}/{temporada}")
    try:
        cli.sesion.headers["X-Requested-With"] = "XMLHttpRequest"
        data = cli.get_json(f"https://understat.com/getLeagueData/{liga}/{temporada}", usar_cache=False)
        jug, fechas, equipos = data["players"], data["dates"], data["teams"]
    except Exception as e:  # formato anterior: JSON escapado dentro de <script>
        log.warning("getLeagueData no respondió JSON (%s); pruebo el HTML de la liga", e)
        html = cli.get_texto(f"https://understat.com/league/{liga}/{temporada}", usar_cache=False)

        def extraer(variable):
            m = re.search(rf"var {variable}\s*=\s*JSON\.parse\('(.+?)'\)", html)
            if not m:
                raise ValueError(f"No encontré {variable}: Understat pudo cambiar su sitio o estar caído")
            return json.loads(m.group(1).encode("utf-8").decode("unicode_escape"))

        jug, fechas, equipos = extraer("playersData"), extraer("datesData"), extraer("teamsData")

    jugadores = pd.DataFrame(jug)
    for c in ["games", "time", "goals", "xG", "assists", "xA", "shots", "key_passes", "npg", "npxG", "xGChain", "xGBuildup"]:
        if c in jugadores:
            jugadores[c] = pd.to_numeric(jugadores[c], errors="coerce")
    partidos = pd.json_normalize(fechas, sep="_")
    filas = []
    for t in (equipos.values() if isinstance(equipos, dict) else equipos):
        for h in t.get("history", []):
            filas.append({"equipo": t.get("title"), **{k: v for k, v in h.items() if not isinstance(v, dict)}})
    return jugadores, partidos, pd.DataFrame(filas)
