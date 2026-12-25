"""Graded triangle meshes of convex bodies touching y = 0 from above at the origin; mirrored for the lower body. Size H(d) = min(Hmax, Hc + grow d), d: distance to the segment |x| <= half, y = 0."""
import numpy as np
from scipy.spatial import Delaunay
def outline(kind):
    """list of smooth pieces (function of 0..1 -> points), inside distance, bottom shape y(x)"""
    if kind == 'disc': return [lambda t: np.stack([np.sin(2 * np.pi * t), 1 - np.cos(2 * np.pi * t)], 1)], lambda P: 1 - np.hypot(P[:, 0], P[:, 1] - 1), lambda x: 1 - np.sqrt(np.maximum(1 - x * x, 0))
    if kind == 'flat': V = np.array([[0., 0], [2, 0], [2, 2], [-2, 2], [-2, 0]]); sh = lambda x: 0 * x
    if kind == 'corner': c = np.sqrt(np.pi / 4) * np.sqrt(2.); V = np.array([[0., 0], [c, c], [0, 2 * c], [-c, c]]); sh = lambda x: abs(x)     # a square of area pi standing on its corner
    W = np.roll(V, -1, 0); pcs = [lambda t, a=a, b=b: a + np.outer(t, b - a) for a, b in zip(V, W)]; T = (W - V) / np.hypot(*(W - V).T)[:, None]; Nn = np.stack([-T[:, 1], T[:, 0]], 1)
    return pcs, lambda P: ((P[:, None] - V[None]) * Nn[None]).sum(2).min(1), sh
def make(kind, Hc, half, grow=.15, Hmax=.12, shift=0.):
    Hmax = max(Hmax, Hc); D = lambda P: np.hypot(np.maximum(np.abs(P[:, 0]) - half, 0.), P[:, 1]); H = lambda P: np.minimum(Hmax, Hc + grow * D(P)); pcs, ins, sh = outline(kind); B = []
    for j, f in enumerate(pcs):
        th = np.linspace(0, 1, 400001); P = f(th); L = np.hypot(*np.diff(P, axis=0).T); I = np.r_[0, np.cumsum(L / H(.5 * (P[1:] + P[:-1])))]; n = int(np.ceil(I[-1])); c = np.arange(n) * I[-1] / n
        if shift and kind == 'disc': c = c + shift * I[-1] / n                                              # nodes of the lower body between those of the upper
        B.append(f(np.interp(c, I, th)))
    B = np.concatenate(B)
    lo = np.array([[-2.2137, -.0002 * Hc - .013]]); S = 4.431; keep = []; c = lo
    while len(c):
        m = c + S / 2; big = S > np.minimum(Hmax, Hc + grow * np.maximum(D(m) - S * .7071, 0)); big &= ins(m) > -S; keep.append(np.c_[m[~big], np.full((~big).sum(), S)]); c = np.concatenate([c[big] + [i * S / 2, j * S / 2] for i in (0, 1) for j in (0, 1)]); S /= 2
    K = np.concatenate(keep)[:, :2]; K = K[ins(K) > .5 * H(K)]; X = np.concatenate([B, K]); T = Delaunay(X).simplices; q = X[T]; ar = .5 * ((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 1, 1] - q[:, 0, 1]) * (q[:, 2, 0] - q[:, 0, 0])); T[ar < 0] = T[ar < 0][:, ::-1]; ar = abs(ar)
    e2 = ((q[:, 0] - q[:, 1]) ** 2).sum(1) + ((q[:, 1] - q[:, 2]) ** 2).sum(1) + ((q[:, 2] - q[:, 0]) ** 2).sum(1); T = T[ar > 1e-6 * e2]; nb = len(B)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, k = np.unique(e, axis=0, return_counts=True); be = u[k == 1]; assert len(be) == nb and be.max() < nb, (len(be), nb)
    return X, T, nb, sh
