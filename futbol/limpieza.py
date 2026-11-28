"""Módulos 2 y 3: limpieza, normalización y unión de fuentes con pandas y numpy."""
from __future__ import annotations

import numpy as np
import pandas as pd
from unidecode import unidecode

# Nombres de columnas distintos según la fuente → un nombre único
MAPA_COLUMNAS = {
    "player_name": "jugador", "playerName": "jugador", "Player": "jugador", "player": "jugador",
    "team_name": "equipo", "teamName": "equipo", "team_title": "equipo", "Squad": "equipo", "team": "equipo",
    "xG": "xg", "npxG": "npxg", "xA": "xa", "Gls": "goles", "goals": "goles", "Min": "minutos", "time": "minutos",
}


def normalizar_nombre(nombre: str) -> str:
    """'Julián Álvarez ' → 'julian alvarez' (sin acentos, minúsculas, espacios simples)."""
    if not isinstance(nombre, str):
        return nombre
    return " ".join(unidecode(nombre).lower().replace("-", " ").split())


def clave_jugador(nombre: str) -> str:
    """Clave tolerante para unir fuentes: primer nombre + último apellido.

    StatsBomb usa nombres completos ('Lionel Andrés Messi Cuccittini') y FBref/Understat
    los cortos ('Lionel Messi'). Esta clave no es perfecta: revisá los que no unen.
    """
    p = normalizar_nombre(nombre).split()
    if len(p) <= 2:
        return " ".join(p)
    return f"{p[0]} {p[-2]}" if len(p) >= 4 else f"{p[0]} {p[-1]}"


def estandarizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={c: MAPA_COLUMNAS[c] for c in df.columns if c in MAPA_COLUMNAS})


def resumen_calidad(df: pd.DataFrame) -> pd.DataFrame:
    """Faltantes, tipo y valores únicos por columna (validación antes de modelar)."""
    return pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "faltantes": df.isna().sum(),
        "pct_faltantes": (100 * df.isna().mean()).round(1),
        "unicos": df.nunique(),
    }).sort_values("faltantes", ascending=False)


def optimizar_tipos(df: pd.DataFrame, max_categorias: int = 200) -> pd.DataFrame:
    """Baja el uso de memoria: enteros chicos, float32 y 'category' para texto repetido."""
    df = df.copy()
    for c in df.select_dtypes(include="integer").columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in df.select_dtypes(include="float").columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if df[c].nunique() <= max_categorias:
            df[c] = df[c].astype("category")
    return df


def claves_candidatas(nombre: str) -> list[str]:
    """Todas las combinaciones 'primer nombre + otro token' de un nombre largo.

    'Kylian Mbappé Lottin' → ['kylian mbappe', 'kylian lottin'], así matchea con 'Kylian Mbappé'.
    """
    p = normalizar_nombre(nombre).split()
    if len(p) <= 2:
        return [" ".join(p)]
    return [f"{p[0]} {t}" for t in p[1:]] + [" ".join(p[i:i + 2]) for i in range(1, len(p) - 1)]


def unir_fuentes(izq: pd.DataFrame, der: pd.DataFrame, sufijos=("_sb", "_ext")) -> pd.DataFrame:
    """Une una tabla con nombres largos (StatsBomb) con otra de nombres cortos (FBref/Understat).

    Cruza por equipo normalizado + cualquier clave candidata del nombre largo. Informa
    cuántos jugadores de la segunda tabla quedaron sin pareja, para revisarlos a mano.
    """
    a, b = izq.copy(), der.copy()
    a["_id"] = range(len(a))
    a["_clave"] = a["jugador"].map(claves_candidatas)
    a = a.explode("_clave")
    b["_clave"] = b["jugador"].map(normalizar_nombre)
    for d in (a, b):
        d["_eq"] = d["equipo"].map(normalizar_nombre)
    m = a.merge(b, on=["_clave", "_eq"], how="inner", suffixes=sufijos).drop_duplicates("_id")
    sin = len(b) - m[f"jugador{sufijos[1]}"].nunique()
    print(f"Unidos: {len(m)} jugadores · sin pareja en la primera tabla: {sin} de {len(b)}")
    return m.drop(columns=["_clave", "_eq", "_id"]).reset_index(drop=True)


# --- numpy aplicado (módulo 2) ---------------------------------------------
def minmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    rango = np.nanmax(x) - np.nanmin(x)
    return np.zeros_like(x) if rango == 0 else (x - np.nanmin(x)) / rango


def zscore(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = np.nanstd(x)
    return np.zeros_like(x) if sd == 0 else (x - np.nanmean(x)) / sd


def media_movil(x, ventana: int = 3) -> np.ndarray:
    """Media móvil con np.convolve; los primeros valores usan la ventana disponible."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return x
    llenas = np.convolve(x, np.ones(ventana) / ventana, mode="valid")
    inicio = [x[: i + 1].mean() for i in range(min(ventana - 1, len(x)))]
    return np.concatenate([inicio, llenas])[: len(x)]


def percentil(serie: pd.Series) -> pd.Series:
    """Percentil (0-100) de cada valor dentro de su grupo."""
    return serie.rank(pct=True, method="average") * 100
