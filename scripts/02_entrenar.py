"""Paso 2: entrena el modelo de xG y lo evalúa fuera de muestra.

Entrena con las ligas y evalúa en Mundial 2022, Copa América 2024 y Euro 2024.
Uso:  python scripts/02_entrenar.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futbol import xg as X  # noqa: E402

Path("modelos").mkdir(exist_ok=True)
tiros = pd.read_parquet("data/tiros.parquet")
train, test = tiros[tiros.rol == "train"], tiros[tiros.rol == "test"]
pen_train = train.tipo_tiro.eq("Penalty")

# Modelos de comparación
simple = X.logistica_simple().fit(X.preparar(train[~pen_train]), train[~pen_train].gol)
modelo = X.ModeloXG().fit(train)
modelo.guardar("modelos/modelo_xg.joblib")

tiros["xg"] = modelo.predict(tiros)
tiros["xg_reglas"] = [X.xg_reglas(d, a) for d, a in zip(tiros.distancia, tiros.angulo)]
tiros["xg_simple"] = simple.predict_proba(X.preparar(tiros))[:, 1]
for c in ["xg_reglas", "xg_simple"]:
    tiros.loc[tiros.tipo_tiro.eq("Penalty"), c] = modelo.tasa_penal
tiros.to_parquet("data/tiros_xg.parquet", index=False)

t = tiros[tiros.rol == "test"]
cols = {"Reglas del curso": "xg_reglas", "Logística simple": "xg_simple",
        "Modelo propio": "xg", "StatsBomb (referencia)": "xg_statsbomb"}
metricas = {n: X.evaluar(t.gol, t[c]) for n, c in cols.items()}
por_torneo = {comp: {n: X.evaluar(g.gol, g[c]) for n, c in cols.items()} for comp, g in t.groupby("competicion")}
calib = {n: X.calibracion(t.gol.values, t[c].values).drop(columns="tramo").round(3).to_dict("records") for n, c in cols.items()}

d = X.preparar(t[~t.tipo_tiro.eq("Penalty")])
pi = permutation_importance(modelo.boost, d, d.gol, scoring="neg_log_loss", n_repeats=5, random_state=0)
imp = sorted([{"variable": c, "importancia": round(float(v), 5)} for c, v in zip(d.columns, pi.importances_mean)
              if c in X.CATEGORICAS + X.NUMERICAS + X.BINARIAS], key=lambda r: -r["importancia"])

json.dump({"global": metricas, "por_torneo": por_torneo, "calibracion": calib, "importancia": imp,
           "n_train": int((~pen_train).sum()), "n_test": int(len(t)), "tasa_penal": round(modelo.tasa_penal, 3)},
          open("data/metricas.json", "w"), ensure_ascii=False, indent=1)

print(pd.DataFrame(metricas).T.to_string())
