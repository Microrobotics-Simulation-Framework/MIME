"""Fitted triangles with thin strips beside the bodies (for thin layers), points and truth on them."""
import numpy as np
from core import *
def strips(M, polys, t):
    """split every water triangle that touches a body into strips parallel to it, at shares t of its height; keeps the mesh conforming"""
    V, T, lab = M; on = np.zeros(len(V), bool)
    for P in polys:
        a, b = P, np.roll(P, -1, 0); L = np.hypot(*(b-a).T)
        for p, q, l in zip(a, b, L):
            e = (q-p)/l; s = (V-p)@e; d = abs((V-p)@np.array([-e[1], e[0]])); on |= (d < 1e-9) & (s > -1e-9) & (s < l+1e-9)
    k = on[T].sum(1); f = lab == 0; go = f & ((k == 1) | (k == 2)); keep = ~go; A = [V[T[keep]]]; Lb = [lab[keep]]; t = np.r_[0., np.sort(t), 1.]
    for n in (1, 2):
        q = T[go & (k == n)]
        if not len(q): continue
        o = on[q]; j = o.argmax(1) if n == 1 else (~o).argmax(1); q = np.take_along_axis(q, (j[:, None]+np.arange(3)) % 3, 1); c, a, b = V[q[:, 0]], V[q[:, 1]], V[q[:, 2]]   # n = 1: c on the body; n = 2: a, b on it
        for u, w in zip(t[:-1], t[1:]):
            if n == 1: p, r, p2, r2 = c+(a-c)*u, c+(b-c)*u, c+(a-c)*w, c+(b-c)*w
            else: p, r, p2, r2 = a+(c-a)*u, b+(c-b)*u, a+(c-a)*w, b+(c-b)*w
            if not (n == 1 and u == 0): A.append(np.stack([p, r, r2], 1)); Lb.append(np.zeros(len(q), int))
            if not (n == 2 and w == 1): A.append(np.stack([p, r2, p2], 1)); Lb.append(np.zeros(len(q), int))
    A = np.concatenate(A); Lb = np.concatenate(Lb); v, i = np.unique(np.round(A.reshape(-1, 2), 10), axis=0, return_inverse=True); T2 = i.reshape(-1, 3); x = np.zeros_like(v); x[i.ravel()] = A.reshape(-1, 2); a, b, c = x[T2[:, 0]], x[T2[:, 1]], x[T2[:, 2]]; s = (b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]; T2[s < 0] = T2[s < 0][:, [0, 2, 1]]; return x, T2, Lb
def cuts(size, ly, r=2.5, first=1.):
    """shares of a triangle's height: thinnest strip = first x layer, then by r"""
    o, z = [], first*ly/size
    while z < .6: o.append(z); z *= r
    return np.array(o)
