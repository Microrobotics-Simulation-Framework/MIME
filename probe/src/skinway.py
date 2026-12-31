"""skinway.py: the way D of a CURVED skin by a plain sum (no closed form): panels halving towards the nearest place, 10 points each; truth: the circle's closed form. Value, first, second and third slopes along the normal"""
import numpy as np, os, sys; sys.argv = sys.argv[:1]
from skin import Eel, R, T
x, w = np.polynomial.legendre.leggauss(10); x = (x + 1) / 2; w = w / 2
class C: c = np.zeros(2)
def closed(X): a, b = T.xy(X); p = (a * a + b * b).sqrt(); m = p * (4 * R) * ((p + R) * (p + R)).inv(); return (p - R) * ((p + R) * (Eel(m) * (2 * R)).inv()).sqrt()
def summed(X, foot, d, q=2.):
    a, b = T.xy(X); tot = a * 0.; n = 0; e = [np.pi]
    while e[-1] > d / R: e.append(e[-1] / q)
    e = np.r_[0., e[::-1]]; e = np.r_[-e[::-1][:-1], e]
    for lo, hi in zip(e[:-1], e[1:]):
        for u, v in zip(x, w): t = foot + lo + (hi - lo) * u; dx, dy = a - R * np.cos(t), b - R * np.sin(t); tot = tot + (dx * dx + dy * dy).pow(-1.5) * ((hi - lo) * v * R); n += 1
    return (tot * .5).pow(-.5), n
for d in (3e-1, 1e-2, 1e-4, 1e-6): X = (R + d) * np.array([[np.cos(.3), np.sin(.3)]]); A = closed(X).c[:, 0]; B, n = summed(X, .3 + .2 * d, d); B = B.c[:, 0]; k = [0, 1, 3, 6]; print('way %.0e: %d terms; sum less closed form, of its size: value and 1st, 2nd, 3rd slope' % (d, n), ['%.0e' % (abs(B[i] - A[i]) / max(abs(A[i]), 1e-3)) for i in k])
