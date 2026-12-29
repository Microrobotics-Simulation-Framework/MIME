"""Bent sheets of scenes.json as solids for the tetrahedral program; geometry written again by stepping along the sheet's line (complex numbers), not taken from the form's file."""
import json, os, cmath, math, numpy as np
from netgen.occ import *
import shapes
ALL = {s['name']: s for s in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scenes.json')))}


class Sheet:
    def __init__(s, d):
        s.name, s.ratio, s.c, s.h, s.arcs, s.beta, s.rot = 'sheet', d['ratio'], np.array(d['c']), np.array(d['half']), d['arcs'], d['beta'], (shapes.turn(d['axis'], d['ang']) if d['ang'] else np.eye(3)); s.rad = 0; e = s.h[0] / 2; k = [-s.h[0], -e, e, s.h[0]]
        s.pieces = [(f'sheet{i}', k[i], k[i + 1], -s.h[2], s.h[2]) for i in range(3)]; s.vol = {p[0]: (p[2] - p[1]) * 4 * s.h[1] * s.h[2] for p in s.pieces}; s.br = np.cumsum([-s.h[0]] + [l for _, l in s.arcs]) if s.beta == 0 else None
    def line(s, a):
        """point and direction of the sheet's middle line at a, from a = 0 out"""
        if s.beta: k = s.arcs[0][0]; return (cmath.exp(1j * k * a) - 1) / (1j * k), cmath.exp(1j * k * a)
        z, t, p, way = 0j, 1 + 0j, 0., 1 if a >= 0 else -1; b = s.br
        while abs(a - p) > 1e-14:
            i = next(j for j in range(len(s.arcs)) if (b[j] - 1e-12 <= p < b[j + 1] - 1e-12 if way > 0 else b[j] + 1e-12 < p <= b[j + 1] + 1e-12) or (way > 0 and j == len(s.arcs) - 1) or (way < 0 and j == 0 and p <= b[1] + 1e-12)); k = s.arcs[i][0]; e = (min(a, b[i + 1]) if i < len(s.arcs) - 1 else a) if way > 0 else (max(a, b[i]) if i > 0 else a); l = e - p
            z += t * (l if abs(k) < 1e-12 else (cmath.exp(1j * k * l) - 1) / (1j * k)); t *= cmath.exp(1j * k * l); p = e
        return z, t
    def at(s, q1, q2, q3):
        cb, sb = math.cos(s.beta), math.sin(s.beta); z, t = s.line(cb * q1 + sb * q2); w = z + 1j * t * q3; b = -sb * q1 + cb * q2; return s.c + s.rot @ np.array([cb * w.real - sb * b, sb * w.real + cb * b, w.imag])
    def solids(s):
        o = []; h1, h3 = s.h[1], s.h[2]; P = lambda *q: gp_Pnt(*map(float, s.at(*q)))
        for n, a, b, *_ in s.pieces:
            if s.beta == 0:
                k = [a] + [v for v in s.br[1:-1] if a + 1e-6 < v < b - 1e-6] + [b]; E = []
                for z, seq in ((-h3, k), (h3, k[::-1])):
                    for u, v in zip(seq[:-1], seq[1:]):
                        i = next(j for j in range(len(s.arcs)) if s.br[j] - 1e-6 <= (u + v) / 2 <= s.br[j + 1] + 1e-6); E.append(Segment(P(u, -h1, z), P(v, -h1, z)) if s.arcs[i][0] == 0 else ArcOfCircle(P(u, -h1, z), P((u + v) / 2, -h1, z), P(v, -h1, z)))
                    E.append(Segment(P(seq[-1], -h1, z), P(seq[-1], -h1, -z)))
                d = s.at(0, h1, 0) - s.at(0, -h1, 0); g = Face(Wire(E)).Extrude(gp_Vec(*map(float, d)))
            else:
                U, V, Z = np.linspace(a, b, 13), np.linspace(-h1, h1, 13), np.linspace(-h3, h3, 13); F = lambda f, A, B: SplineSurfaceInterpolation(np.array([[s.at(*f(u, v)) for v in B] for u in A]))
                g = Solid(Glue([F(lambda u, v: (u, v, -h3), U, V), F(lambda u, v: (u, v, h3), U, V), F(lambda u, v: (u, -h1, v), U, Z), F(lambda u, v: (u, h1, v), U, Z), F(lambda u, v: (a, u, v), V, Z), F(lambda u, v: (b, u, v), V, Z)]))
            o.append((n, g))
        return o
    def on_cut(s, p): return any(np.linalg.norm(np.array(p) - s.at(e, 0, 0)) < .3 * s.h[1] and False for e in (0,))
    load = shapes.Body.load


_scene = shapes.scene
def scene(name):
    if name not in ALL: return _scene(name)
    d = ALL[name]; b = Sheet(d); return [b], shapes.sheet_loads(b), float(d['al']), d['mirror']
shapes.scene = scene
