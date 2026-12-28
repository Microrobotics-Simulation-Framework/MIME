"""Splines that touch a body in several separate pieces (across a slot, between fins): which piece is which. All in the rest shape, once."""
import numpy as np
from core import _inpoint
def _clip(a, b, lo, hi):                           # do the segments a-b meet the box?
    d = b-a; t0, t1 = np.zeros(len(a)), np.ones(len(a)); ok = np.ones(len(a), bool)
    for k in (0, 1):
        z = abs(d[:, k]) < 1e-14; ok &= ~z | ((a[:, k] > lo[k]) & (a[:, k] < hi[k])); e = np.where(z, 1., d[:, k]); u, v = (lo[k]-a[:, k])/e, (hi[k]-a[:, k])/e; t0 = np.where(z, t0, np.maximum(t0, np.minimum(u, v))); t1 = np.where(z, t1, np.minimum(t1, np.maximum(u, v)))
    return ok & (t1 > t0+1e-12)
class Pieces:
    def __init__(s, poly):
        import triangle as tr
        n = len(poly); s.P = poly; t = tr.triangulate(dict(vertices=poly, segments=np.stack([np.arange(n), (np.arange(n)+1) % n], 1)), 'pq20'); s.V, s.T = t['vertices'], t['triangles']; E = np.sort(np.concatenate([s.T[:, [0, 1]], s.T[:, [1, 2]], s.T[:, [2, 0]]]), 1); own = np.tile(np.arange(len(s.T)), 3); o = np.lexsort(E.T); E, own = E[o], own[o]; q = np.flatnonzero((E[1:] == E[:-1]).all(1)); s.E, s.pair = E[q], np.stack([own[q], own[q+1]], 1)
        a, b, c = [s.V[s.T[:, k]] for k in range(3)]; s.a = a; s.J = np.linalg.inv(np.stack([b-a, c-a], 2))
    def find(s, X):                                # triangle of each point (nearest one if just outside)
        o = np.zeros(len(X), int)
        for q in np.array_split(np.arange(len(X)), max(1, len(X)*len(s.T)//2000000)): l = np.einsum('tij,ntj->nti', s.J, X[q][:, None]-s.a[None]); o[q] = np.minimum(l.min(2), 1-l.sum(2)).argmax(1)
        return o
    def split(s, lo, hi):                          # piece of each triangle inside the box: 0, 1, ..; -1 = not in the box
        if (np.array(lo) >= s.P.max(0)).any() or (np.array(hi) <= s.P.min(0)).any(): return None
        V = s.V[s.T]; m = np.zeros(len(s.T), bool)
        for k in range(3): m |= _clip(V[:, k], V[:, (k+1) % 3], lo, hi)
        c = np.einsum('tij,tj->ti', s.J, (np.array(lo)+hi)/2-s.a); m |= (c.min(1) > 0) & (c.sum(1) < 1); f = np.arange(len(s.T))
        def r(i):
            while f[i] != i: i = f[i]
            return i
        for (i, j) in s.pair[_clip(s.V[s.E[:, 0]], s.V[s.E[:, 1]], lo, hi)]: f[r(i)] = r(j)
        g = np.array([r(i) for i in range(len(f))]); u = np.unique(g[m]); return np.where(m, np.searchsorted(u, g), -1) if len(u) > 1 else None
