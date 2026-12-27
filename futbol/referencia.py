"""Segunda referencia: 1X2 con los goles de la temporada de cada equipo (sin cuotas ni entrenamiento).

En 17.923 partidos jugados acertó 48,7% del 1X2 y 76,0% de la doble (las casas: 51,0% y 77,4%; siempre local: 44%).
"""
from math import exp, factorial

GL, GV = 1.544, 1.232   # goles promedio de local y visitante (22.540 partidos, 49 ligas)
K = 10                  # partidos "promedio" que se le suman a cada equipo para no exagerar con pocos datos
MINIMO = 5              # con menos partidos no se muestra


def prob_estadisticas(local, visitante):
    """Cada equipo: [partidos, goles a favor, goles en contra]. Devuelve [p1, pX, p2] o None si hay pocos partidos."""
    if min(local[0], visitante[0]) < MINIMO:
        return None
    m0 = (GL + GV) / 2
    m = (sum(local[1:]) + sum(visitante[1:]) + 40 * m0) / (2 * local[0] + 2 * visitante[0] + 40)
    at = lambda t: (t[1] + K * m) / (t[0] + K) / m
    de = lambda t: (t[2] + K * m) / (t[0] + K) / m
    ll, lv = m * GL / m0 * at(local) * de(visitante), m * GV / m0 * at(visitante) * de(local)
    poi = lambda x, n: exp(-x) * x ** n / factorial(n)
    p = [0.0, 0.0, 0.0]
    for i in range(12):
        for j in range(12):
            p[0 if i > j else 1 if i == j else 2] += poi(ll, i) * poi(lv, j)
    return [x / sum(p) for x in p]
