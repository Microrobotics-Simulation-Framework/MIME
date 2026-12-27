"""connected parts of the fluid in one square cell after all solids are taken out together: convex pieces that share a side"""
import numpy as np
from geo import *
from pqm import clip
def gon(b, n=256):
    if isinstance(b, Poly): return b.V, b.N*(-1 if b.outer else 1)
    z = np.arange(n)*2*np.pi/n; m = z+np.pi/n; return b.c+b.a*np.stack([np.cos(z), np.sin(z)], 1), np.stack([np.cos(m), np.sin(m)], 1)
def square(x, h): return np.array([[x[0], x[1]], [x[0]+h, x[1]], [x[0]+h, x[1]+h], [x[0], x[1]+h]])
def area(P): x, y = (P-P[0]).T; return .5*abs(np.sum(x*np.roll(y, -1)-y*np.roll(x, -1)))
def cutout(P, V, N):
    """parts of P outside the convex shape; the part inside"""
    o = []
    for v, n in zip(V, N):
        c = v@n; Q, m = clip(P, len(P), n[0], n[1], c)
        if m: o.append(Q[:m])
        Q, m = clip(P, len(P), -n[0], -n[1], -c)
        if not m: return o, None
        P = Q[:m]
    return o, P
def clipcell(b, x, h):
    """what of the solid lies in the cell, as convex pieces"""
    o, i = cutout(square(x, h), *gon(b))
    return o if b.outer else [] if i is None else [i]
def overlap(A, B, h):
    for P in A:
        for Q in B:
            R = P; x, y = np.roll(Q, -1, 0)-Q, None; s = np.sign(np.sum((Q-Q[0])[:, 0]*np.roll(Q-Q[0], -1, 0)[:, 1]-(Q-Q[0])[:, 1]*np.roll(Q-Q[0], -1, 0)[:, 0]))
            for v, t in zip(Q, x):
                n = s*np.array([-t[1], t[0]]); l = np.hypot(*n)
                if l < 1e-14*h: continue
                n = n/l; R2, m = clip(R, len(R), n[0], n[1], v@n)
                if not m: R = None; break
                R = R2[:m]
            if R is not None and area(R) > 1e-22*h*h: return True
    return False
def halves(P):
    """outward normals and offsets of a convex piece"""
    T = np.roll(P, -1, 0)-P; l = np.hypot(*T.T); k = l > 1e-13; T = T[k]/l[k][:, None]; V = P[k]; s = np.sign(np.sum((P-P[0])[:, 0]*np.roll(P-P[0], -1, 0)[:, 1]-(P-P[0])[:, 1]*np.roll(P-P[0], -1, 0)[:, 0])); N = s*np.stack([T[:, 1], -T[:, 0]], 1); return N, np.sum(V*N, 1), V, T, l[k]
def parts(bodies, x, h):
    L = [square(x, h)]
    for b in bodies:
        V, N = gon(b); M = []
        for P in L:
            o, i = cutout(P, V, N)
            M += ([] if i is None else [i]) if b.outer else o
        L = [P for P in M if area(P) > .5e-11*np.abs(P-P[0]).sum(1).max()]
    G = [halves(P) for P in L]; n = len(L); lab = np.arange(n)
    def meet(A, B):
        for N, c, V, T, l in zip(*A):
            for N2, c2, V2, T2, l2 in zip(*B):
                if N@N2 > -1+1e-9 or abs(c+c2) > 1e-10*h: continue
                a, b = sorted(((V2-V)@T, (V2+l2*T2-V)@T))
                if min(b, l)-max(a, 0) > 1e-10*h: return True
        return False
    for i in range(n):
        for j in range(i):
            if lab[i] != lab[j] and meet(G[i], G[j]): lab[lab == lab[i]] = lab[j]
    return G, np.unique(lab, return_inverse=True)[1].ravel() if n else lab
def whichpart(J, X):
    G, lab = J
    if not len(G): return np.zeros(len(X), int)
    return lab[np.argmin([np.max(X@N.T-c, 1) for N, c, *_ in G], 0)]
