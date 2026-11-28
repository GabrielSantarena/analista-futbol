"""Módulo 5: modelo de expected goals (xG), del modelo de reglas al machine learning."""
from __future__ import annotations

import math

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

CATEGORICAS = ["parte_cuerpo", "tecnica", "tipo_tiro", "patron_juego", "tipo_pase", "altura_pase"]
BINARIAS = ["primer_toque", "bajo_presion", "mano_a_mano", "tras_regate", "arquero_en_linea"]
NUMERICAS = ["distancia", "angulo", "rivales_cono", "rivales_cerca", "arquero_dist"]


def xg_reglas(distancia: float, angulo: float) -> float:
    """El modelo de reglas del curso (punto de partida)."""
    if distancia < 10 and angulo > 0.3:
        return 0.6
    if 10 <= distancia < 20 and angulo > 0.2:
        return 0.3
    return 0.05


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["arquero_dist"] = df["arquero_dist"].fillna(1.5)
    df["arquero_en_linea"] = df["arquero_en_linea"].fillna(1)
    df["log_distancia"] = np.log1p(df["distancia"])
    return df


def logistica_simple() -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), ["log_distancia", "angulo"])])
    return Pipeline([("pre", pre), ("modelo", LogisticRegression(max_iter=1000))])


def logistica_completa() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), CATEGORICAS),
        ("dist", SplineTransformer(n_knots=6, degree=3), ["distancia"]),
        ("ang", SplineTransformer(n_knots=5, degree=3), ["angulo"]),
        ("num", StandardScaler(), ["rivales_cono", "rivales_cerca", "arquero_dist"] + BINARIAS),
    ])
    return Pipeline([("pre", pre), ("modelo", LogisticRegression(max_iter=3000))])


def boosting() -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), CATEGORICAS),
        ("num", "passthrough", NUMERICAS + BINARIAS),
    ])
    return Pipeline([("pre", pre), ("modelo", HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=20, min_samples_leaf=80,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=42))])


class ModeloXG:
    """Ensamble de regresión logística + gradient boosting. Penales: tasa histórica."""

    def __init__(self):
        self.logit = logistica_completa()
        self.boost = boosting()
        self.tasa_penal = 0.76

    def fit(self, tiros: pd.DataFrame):
        df = preparar(tiros)
        pen = df["tipo_tiro"] == "Penalty"
        if pen.any():
            self.tasa_penal = float(df.loc[pen, "gol"].mean())
        d = df[~pen]
        self.logit.fit(d, d["gol"])
        self.boost.fit(d, d["gol"])
        return self

    def predict(self, tiros: pd.DataFrame) -> np.ndarray:
        df = preparar(tiros)
        p = (self.logit.predict_proba(df)[:, 1] + self.boost.predict_proba(df)[:, 1]) / 2
        return np.where(df["tipo_tiro"].eq("Penalty"), self.tasa_penal, p)

    def guardar(self, ruta="modelos/modelo_xg.joblib"):
        joblib.dump(self, ruta)

    @staticmethod
    def cargar(ruta="modelos/modelo_xg.joblib") -> "ModeloXG":
        return joblib.load(ruta)


def tiro_manual(x: float, y: float, **kw) -> pd.DataFrame:
    """Arma un tiro de una fila para la calculadora (coordenadas StatsBomb)."""
    dist = math.hypot(120 - x, 40 - y)
    ang = abs(math.atan2(44 - y, 120 - x) - math.atan2(36 - y, 120 - x))
    base = {"distancia": dist, "angulo": ang, "parte_cuerpo": "Right Foot", "tecnica": "Normal",
            "tipo_tiro": "Open Play", "patron_juego": "Regular Play", "tipo_pase": "otro",
            "altura_pase": "Ground Pass", "primer_toque": 0, "bajo_presion": 0, "mano_a_mano": 0,
            "tras_regate": 0, "rivales_cono": 1, "rivales_cerca": 0, "arquero_dist": 1.5, "arquero_en_linea": 1}
    base.update(kw)
    return pd.DataFrame([base])


def evaluar(y, p) -> dict:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"log_loss": round(log_loss(y, p), 4), "brier": round(brier_score_loss(y, p), 4),
            "auc": round(roc_auc_score(y, p), 4), "goles": int(np.sum(y)), "xg_total": round(float(p.sum()), 1)}


def calibracion(y, p, cortes=(0, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4, 0.6, 1.0)) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["tramo"] = pd.cut(d.p, list(cortes), include_lowest=True)
    return d.groupby("tramo", observed=True).agg(xg_predicho=("p", "mean"), gol_real=("y", "mean"), tiros=("y", "size")).reset_index()
