"""Sondeo temporal: ¿los lesionados mejoran el acierto? (2022-2024, 5 ligas)"""
import os, io, json, time, unicodedata, difflib, requests, numpy as np, pandas as pd
from collections import defaultdict
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, KFold
H = {"x-apisports-key": os.environ["API_FOOTBALL_KEY"]}
def nota(t, x): print(f"::notice title={t}::" + json.dumps(x, ensure_ascii=False)[:3500])
sin = lambda t: unicodedata.normalize("NFD", t).encode("ascii", "ignore").decode().lower().replace(" fc", "").replace("fc ", "")
def p3(l, v):
    a = np.outer(poisson.pmf(range(11), l), poisson.pmf(range(11), v)); return np.array([np.tril(a, -1).sum(), np.trace(a), np.triu(a, 1).sum()]) / a.sum()
filas, info = [], {}
for lid, cod in ((39, "E0"), (140, "SP1"), (135, "I1"), (78, "D1"), (61, "F1")):
    for s in (2022, 2023, 2024):
        time.sleep(6.5)
        j = requests.get("https://v3.football.api-sports.io/injuries", headers=H, params={"league": lid, "season": s}, timeout=60).json()
        cnt, dia, quien = defaultdict(int), {}, defaultdict(set)
        for x in j.get("response", []):
            f = x["fixture"]["id"]; dia[f] = x["fixture"]["date"][:10]; quien[f].add(x["team"]["name"])
            if x["player"]["type"] == "Missing Fixture": cnt[(x["fixture"]["date"][:10], x["team"]["name"])] += 1
        t = requests.get(f"https://www.football-data.co.uk/mmz4281/{s%100:02d}{(s+1)%100:02d}/{cod}.csv", timeout=60)
        d = pd.read_csv(io.BytesIO(t.content), encoding="latin-1").dropna(subset=["FTR"]); d["f"] = pd.to_datetime(d.Date, dayfirst=True).dt.strftime("%Y-%m-%d")
        # emparejar nombres por coincidencia de fechas y parecido
        eqs, api = sorted(set(d.HomeTeam)), sorted({k[1] for k in cnt})
        fe = {e: set(d[(d.HomeTeam == e) | (d.AwayTeam == e)].f) for e in eqs}; fa = defaultdict(set)
        for (f, e) in cnt: fa[e].add(f)
        m = {}
        for e in api:
            m[e] = max(eqs, key=lambda q: 2 * len(fe[q] & fa[e]) / max(1, len(fa[e])) + difflib.SequenceMatcher(None, sin(q), sin(e)).ratio())
        c2 = defaultdict(int)
        for (f, e), n in cnt.items(): c2[(f, m[e])] += n
        info[f"{cod}{s}"] = [len(j.get("response", [])), len(api), len(set(m.values()))]
        T = defaultdict(lambda: [0, 0, 0])
        for r in d.itertuples():
            h, a = T[r.HomeTeam], T[r.AwayTeam]; K, g = 6, 1.4
            at = lambda t: (t[1] + K * g) / (t[0] + K) / g; de = lambda t: (t[2] + K * g) / (t[0] + K) / g
            q = np.array([1 / getattr(r, c) for c in ("AvgH", "AvgD", "AvgA")]); ab = np.array([1 / getattr(r, c) for c in ("AvgCH", "AvgCD", "AvgCA")])
            if min(h[0], a[0]) >= 8: filas.append((*(q / q.sum()), *(ab / ab.sum()), *p3(1.52 * at(h) * de(a), 1.25 * at(a) * de(h)), c2[(r.f, r.HomeTeam)], c2[(r.f, r.AwayTeam)], "HDA".index(r.FTR)))
            h[0] += 1; h[1] += r.FTHG; h[2] += r.FTAG; a[0] += 1; a[1] += r.FTAG; a[2] += r.FTHG
o = np.array(filas, float); o = o[~np.isnan(o).any(1)]; y = o[:, 11].astype(int); il, iv = o[:, 9], o[:, 10]
nota("Datos", {"n": len(o), "bajas_prom": [il.mean(), iv.mean()], "ligas": info})
def ev(X):
    p = cross_val_predict(LogisticRegression(C=1, max_iter=2000), X, y, cv=KFold(10, shuffle=True, random_state=1), method="predict_proba")
    return [round(100 * (p.argmax(1) == y).mean(), 2), round(100 * (p.argmin(1) != y).mean(), 2), round(-np.log(p[range(len(y)), y]).mean(), 5)]
B = np.c_[il - iv, il + iv] / 5
r = {}
for n, P in (("cuota_previa", o[:, :3]), ("cuota_cierre", o[:, 3:6]), ("estadisticas", o[:, 6:9])):
    X = np.log(P[:, [0, 2]] / P[:, [1]]); r[n] = {"sin": ev(X), "con": ev(np.c_[X, B]), "coef": LogisticRegression(C=1, max_iter=2000).fit(np.c_[X, B], y).coef_[:, 2].round(3).tolist()}
nota("Resultado", r)
g = {}
for a, b in ((-20, -4), (-3, -2), (-1, 1), (2, 3), (4, 20)):
    k = (il - iv >= a) & (il - iv <= b); g[f"{a}..{b}"] = [int(k.sum()), round((y[k] == 0).mean(), 3), round(o[k, 0].mean(), 3), round(o[k, 6].mean(), 3)]
nota("Local gana: real, casas, estad", g)
