"""Módulos 6 y 7: visualizaciones con matplotlib y mplsoccer (tema oscuro consistente)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from mplsoccer import Pitch, PyPizza, Radar, VerticalPitch

FONDO, LINEA, TEXTO, MUTED = "#0f1720", "#5b6573", "#e8edf2", "#9aa4b1"
VERDE, ROJO, AZUL, ROSA, AMARILLO = "#2ecc71", "#e74c3c", "#3d8bff", "#ff5fb0", "#f5a623"


PARTICULAS = {"de", "di", "da", "del", "van", "von", "der", "dos", "das", "le", "la", "mac", "ben"}


def apellido(nombre: str) -> str:
    """Nombre corto para etiquetas: 'Lionel Andrés Messi Cuccittini' → 'Messi', 'Rodrigo Javier De Paul' → 'De Paul'."""
    p = str(nombre).split()
    if len(p) == 1:
        return p[0]
    if len(p) == 2:
        return p[1]
    if p[-2].lower() in PARTICULAS:
        return f"{p[-2]} {p[-1]}"
    return p[-2] if len(p) >= 4 else p[-1]


def _fig_oscura(fig, ax=None):
    fig.set_facecolor(FONDO)
    if ax is not None:
        ax.set_facecolor(FONDO)
    return fig


def _ejes_oscuros(ax):
    ax.set_facecolor(FONDO)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_color("#2c3744")
    ax.xaxis.label.set_color(TEXTO)
    ax.yaxis.label.set_color(TEXTO)
    ax.title.set_color(TEXTO)


# --- tiros -----------------------------------------------------------------
def mapa_tiros(tiros: pd.DataFrame, col_xg="xg", titulo="", ax=None):
    """Media cancha vertical: tamaño = xG, verde = gol, forma = parte del cuerpo."""
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color=FONDO, line_color=LINEA, pad_bottom=0.5)
    if ax is None:
        fig, ax = pitch.draw(figsize=(7, 6))
    else:
        fig = ax.figure
        pitch.draw(ax=ax)
    _fig_oscura(fig)
    formas = {"Head": "^", "Left Foot": "o", "Right Foot": "o"}
    for parte, marker in [("pie", "o"), ("Head", "^")]:
        sub = tiros[tiros.parte_cuerpo.eq("Head")] if parte == "Head" else tiros[~tiros.parte_cuerpo.eq("Head")]
        no, si = sub[sub.gol == 0], sub[sub.gol == 1]
        pitch.scatter(no.x, no.y, s=no[col_xg] * 900 + 20, c=MUTED, alpha=0.4, marker=marker, edgecolors="none", ax=ax)
        pitch.scatter(si.x, si.y, s=si[col_xg] * 900 + 20, c=VERDE, alpha=0.9, marker=marker, edgecolors="white", linewidth=0.7, ax=ax)
    leyenda = [Line2D([], [], marker="o", ls="", color=VERDE, label="Gol"),
               Line2D([], [], marker="o", ls="", color=MUTED, label="Sin gol"),
               Line2D([], [], marker="^", ls="", color=MUTED, label="De cabeza")]
    ax.legend(handles=leyenda, loc="lower left", facecolor=FONDO, edgecolor=LINEA, labelcolor=TEXTO, fontsize=9)
    if titulo:
        ax.set_title(titulo, color=TEXTO, fontsize=13)
    return fig


def densidad_tiros(tiros: pd.DataFrame, titulo=""):
    """Mapa de calor (KDE) de desde dónde se remata."""
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color=FONDO, line_color=LINEA, line_zorder=2)
    fig, ax = pitch.draw(figsize=(7, 6))
    _fig_oscura(fig)
    if len(tiros) >= 5:
        pitch.kdeplot(tiros.x, tiros.y, ax=ax, fill=True, levels=60, thresh=0.05, cmap="magma", alpha=0.9)
    ax.set_title(titulo, color=TEXTO, fontsize=13)
    return fig


def xg_flow(tiros: pd.DataFrame, local: str, visitante: str, col_xg="xg", titulo=""):
    """xG acumulado minuto a minuto de los dos equipos, con los goles marcados."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    _fig_oscura(fig, ax)
    _ejes_oscuros(ax)
    fin = max(95, int(tiros.minuto.max()) + 3 if len(tiros) else 95)
    for eq, color in [(local, AZUL), (visitante, ROSA)]:
        t = tiros[tiros.equipo == eq].sort_values(["minuto", "segundo"])
        mins = np.concatenate([[0], t.minuto.values + t.segundo.values / 60, [fin]])
        acum = np.concatenate([[0], t[col_xg].cumsum().values, [t[col_xg].sum()]])
        ax.step(mins, acum, where="post", color=color, lw=2.5, label=f"{eq}  {t[col_xg].sum():.2f} xG · {int(t.gol.sum())} goles")
        g = t[t.gol == 1]
        ax.scatter(g.minuto + g.segundo / 60, g[col_xg].values * 0 + np.interp(g.minuto + g.segundo / 60, mins, acum),
                   s=140, color=color, edgecolor="white", zorder=5)
        for _, r in g.iterrows():
            ax.annotate(apellido(r.get("apodo", r.jugador)),
                        (r.minuto + r.segundo / 60, np.interp(r.minuto + r.segundo / 60, mins, acum)),
                        xytext=(4, 8), textcoords="offset points", color=TEXTO, fontsize=8)
    ax.axvline(45, color=LINEA, ls=":", lw=1)
    if fin > 100:
        ax.axvline(90, color=LINEA, ls=":", lw=1)
    ax.set_xlim(0, fin)
    ax.set_xlabel("Minuto")
    ax.set_ylabel("xG acumulado")
    ax.grid(axis="y", color="#1f2a36")
    ax.legend(facecolor=FONDO, edgecolor=LINEA, labelcolor=TEXTO, loc="upper left")
    ax.set_title(titulo, color=TEXTO)
    fig.tight_layout()
    return fig


# --- pases y toques --------------------------------------------------------
def red_pases(nodos: pd.DataFrame, aristas: pd.DataFrame, titulo="", color=AZUL):
    """Red de pases: nodo en la posición media, grosor según cantidad de pases."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color=FONDO, line_color=LINEA)
    fig, ax = pitch.draw(figsize=(10, 6.8))
    _fig_oscura(fig)
    pos = nodos.set_index("jugador")
    if len(aristas):
        mx = aristas.pases.max()
        for _, a in aristas.iterrows():
            if a.a in pos.index and a.b in pos.index:
                pitch.lines(pos.loc[a.a, "x"], pos.loc[a.a, "y"], pos.loc[a.b, "x"], pos.loc[a.b, "y"],
                            lw=1 + 9 * a.pases / mx, color=color, alpha=0.25 + 0.6 * a.pases / mx, zorder=1, ax=ax)
    if len(nodos):
        tam = 300 + 1500 * nodos.participaciones / nodos.participaciones.max()
        pitch.scatter(nodos.x, nodos.y, s=tam, color=FONDO, edgecolors=color, linewidth=2.5, zorder=2, ax=ax)
        for _, n in nodos.iterrows():
            pitch.annotate(str(int(n.dorsal)) if pd.notna(n.dorsal) else "", (n.x, n.y), ax=ax, color=TEXTO,
                           va="center", ha="center", fontsize=11, fontweight="bold", zorder=3)
            pitch.annotate(apellido(n.get("apodo", n.jugador)), (n.x, n.y + 4.6), ax=ax, color=TEXTO, va="center", ha="center",
                           fontsize=8, zorder=3, bbox={"facecolor": FONDO, "edgecolor": "none", "alpha": 0.7, "pad": 1})
    ax.set_title(titulo, color=TEXTO, fontsize=13)
    return fig


def mapa_calor(grilla: pd.DataFrame, titulo="", nx=12, ny=8):
    """Mapa de calor de toques a partir de la grilla nx × ny."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color=FONDO, line_color=LINEA, line_zorder=2)
    fig, ax = pitch.draw(figsize=(9, 6.2))
    _fig_oscura(fig)
    xs = np.repeat((grilla.i.values + 0.5) * 120 / nx, grilla.n.values)
    ys = np.repeat((grilla.j.values + 0.5) * 80 / ny, grilla.n.values)
    if len(xs):
        stat = pitch.bin_statistic(xs, ys, statistic="count", bins=(nx, ny), normalize=True)
        pitch.heatmap(stat, ax=ax, cmap="magma", edgecolors=FONDO)
        stat_lbl = dict(stat)
        stat_lbl["statistic"] = np.where(stat["statistic"] >= 0.01, stat["statistic"], 0)
        pitch.label_heatmap(stat_lbl, ax=ax, str_format="{:.0%}", color=TEXTO, fontsize=8, ha="center", va="center",
                            exclude_zeros=True)
    ax.set_title(titulo, color=TEXTO, fontsize=13)
    return fig


# --- comparaciones -----------------------------------------------------------
def radar_comparativo(params, v1, v2, lo, hi, nombre1, nombre2):
    """Radar de dos jugadores con mplsoccer (API real: setup_axis + draw_radar_compare)."""
    hi = [h if h > l else l + 1e-6 for l, h in zip(lo, hi)]
    v1 = [float(np.clip(v, l, h)) for v, l, h in zip(v1, lo, hi)]
    v2 = [float(np.clip(v, l, h)) for v, l, h in zip(v2, lo, hi)]
    radar = Radar(params, lo, hi, round_int=[False] * len(params), num_rings=4, ring_width=1, center_circle_radius=1)
    fig, ax = radar.setup_axis(figsize=(7, 7.6))
    _fig_oscura(fig, ax)
    radar.draw_circles(ax=ax, facecolor="#1b2430", edgecolor="#2c3744")
    radar.draw_radar_compare(v1, v2, ax=ax, kwargs_radar={"facecolor": AZUL, "alpha": 0.55},
                             kwargs_compare={"facecolor": ROSA, "alpha": 0.55})
    radar.draw_range_labels(ax=ax, fontsize=8, color=MUTED)
    radar.draw_param_labels(ax=ax, fontsize=10, color=TEXTO)
    fig.subplots_adjust(top=0.88)
    fig.text(0.05, 0.96, nombre1, color=AZUL, fontsize=12, fontweight="bold", va="top")
    fig.text(0.95, 0.96, nombre2, color=ROSA, fontsize=12, fontweight="bold", va="top", ha="right")
    return fig


def pizza_percentiles(params, percentiles, valores, nombre, subtitulo=""):
    """Gráfico 'pizza' de scouting: percentil del jugador en cada métrica."""
    pz = PyPizza(params=params, background_color=FONDO, straight_line_color="#2c3744", last_circle_color="#2c3744",
                 other_circle_color="#1f2a36", straight_line_lw=1, other_circle_lw=1, inner_circle_size=12)
    colores = [AZUL if i < len(params) / 3 else (AMARILLO if i < 2 * len(params) / 3 else VERDE) for i in range(len(params))]
    fig, ax = pz.make_pizza([round(float(p)) for p in percentiles], figsize=(7.5, 8), slice_colors=colores,
                            value_colors=[FONDO] * len(params), value_bck_colors=colores, blank_alpha=0.15,
                            kwargs_slices={"edgecolor": FONDO, "linewidth": 1},
                            kwargs_params={"color": TEXTO, "fontsize": 9},
                            kwargs_values={"color": FONDO, "fontsize": 9, "fontweight": "bold",
                                           "bbox": {"edgecolor": FONDO, "boxstyle": "round,pad=0.2", "lw": 1}})
    fig.text(0.5, 0.975, nombre, ha="center", color=TEXTO, fontsize=15, fontweight="bold")
    fig.text(0.5, 0.945, subtitulo, ha="center", color=MUTED, fontsize=10)
    return fig


def goles_vs_xg(tabla: pd.DataFrame, etiqueta="apodo", n=8):
    """Barras horizontales: los que más superaron y los que menos alcanzaron su xG."""
    if etiqueta not in tabla:
        etiqueta = "jugador"
    t = tabla.assign(dif=tabla.goles - tabla.xg)
    top = pd.concat([t.nlargest(n, "dif"), t.nsmallest(n, "dif")]).drop_duplicates(etiqueta).sort_values("dif")
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1))
    _fig_oscura(fig, ax)
    _ejes_oscuros(ax)
    ax.barh(top[etiqueta], top.dif, color=[VERDE if v > 0 else ROJO for v in top.dif])
    ax.axvline(0, color=LINEA)
    ax.set_xlabel("Goles − xG")
    fig.tight_layout()
    return fig


def dispersion_equipos(eq: pd.DataFrame):
    """xG a favor vs xG en contra por partido: arriba a la derecha = domina."""
    fig, ax = plt.subplots(figsize=(8, 6.5))
    _fig_oscura(fig, ax)
    _ejes_oscuros(ax)
    ax.scatter(eq.xg_favor_pp, eq.xg_contra_pp, s=60, color=AZUL, alpha=0.8)
    for _, r in eq.iterrows():
        ax.annotate(r.equipo, (r.xg_favor_pp, r.xg_contra_pp), xytext=(4, 3), textcoords="offset points", color=MUTED, fontsize=8)
    ax.axvline(eq.xg_favor_pp.mean(), color=LINEA, ls=":")
    ax.axhline(eq.xg_contra_pp.mean(), color=LINEA, ls=":")
    ax.invert_yaxis()
    ax.set_xlabel("xG a favor por partido")
    ax.set_ylabel("xG en contra por partido (invertido)")
    fig.tight_layout()
    return fig


def calibracion_plot(curvas: dict[str, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _fig_oscura(fig, ax)
    _ejes_oscuros(ax)
    ax.plot([0, 0.8], [0, 0.8], "--", color=LINEA, label="Perfecto")
    colores = [ROJO, AMARILLO, VERDE, AZUL, ROSA]
    for (nombre, c), col in zip(curvas.items(), colores):
        ax.plot(c.xg_predicho, c.gol_real, "o-", color=col, label=nombre)
    ax.set_xlabel("xG predicho")
    ax.set_ylabel("% de gol real")
    ax.legend(facecolor=FONDO, edgecolor=LINEA, labelcolor=TEXTO)
    fig.tight_layout()
    return fig
