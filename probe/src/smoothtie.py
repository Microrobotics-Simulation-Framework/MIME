"""Strength of a cut between two places as integrals along the outline of the solid between them: how much outline lies past the cells (the way round is
short while that is little), and how narrow the way round is (integral of one over gap cubed). No search for a nearest place; continuous in the pose."""
import numpy as np
from geo import *
G4 = np.polynomial.legendre.leggauss(4)
def whole(s, b, whichsolid):
    """the outline in 200 pieces a side (400 a disc): their ends, middles, lengths and gaps to other solids"""
    if not hasattr(s, 'rim2'): s.rim2 = {}
    if b in s.rim2: return s.rim2[b]
    B = s.bodies[b]
    if isinstance(B, Disc): z = np.arange(401)*2*np.pi/400; E = [B.c+B.a*np.stack([np.cos(z), np.sin(z)], 1)]; f = lambda x: B.c+B.a*np.stack([np.cos(x*2*np.pi), np.sin(x*2*np.pi)], 1); F = [f]; L = [2*np.pi*B.a]
    else: F = [lambda x, V=V, T=T, L=L: V+T*(L*x)[:, None] for V, T, L in zip(B.V, B.T, B.L)]; L = list(B.L)
    oth = [q for k, q in enumerate(s.bodies) if s.grp[k] != s.grp[b]]; o = []; C, E = pack(oth)
    for f, l in zip(F, L):
        n = 400 if isinstance(B, Disc) else 200; x = (np.arange(n)+.5)/n; P = f(x); g = np.where(whichsolid(P, C, E) >= 0, 0, np.min([q.dist(P) for q in oth], 0)) if oth else np.full(n, np.inf); o.append((f(np.arange(n+1)/n), g, l/n))
    s.rim2[b] = o; return o
def way(s, b, cA, cB, leaves, reach, low, whichsolid):
    """conductance of the join round part b: both sides of the line through the two places, added"""
    B = s.bodies[b]; n = cB-cA; n = n/np.hypot(*n); t = s.tree; side = lambda X: n[0]*(X[..., 1]-cA[1])-n[1]*(X[..., 0]-cA[0])
    lo = np.min([t.X[i] for i in leaves], 0); hi = np.max([t.X[i]+t.H[i] for i in leaves], 0); m = (lo+hi)/2; _, H = s.past(m[None], leaves); R = 3*H+np.hypot(*(hi-lo))/2; K = int(np.ceil(4*R/H)); P = []; W = []
    if isinstance(B, Disc):
        w0 = np.arctan2(*(m-B.c)[::-1]); q = side(B.c); br = np.arange(-K, K+1)*H/4/B.a; br = br[np.abs(br) < np.pi]; br = np.r_[-np.pi, br, np.pi] if K*H/4/B.a > np.pi else br
        if abs(q) < B.a: al = np.arctan2(n[0], -n[1]); be = np.arccos(-q/B.a); z = (np.array([al-be, al+be])-w0+np.pi) % (2*np.pi)-np.pi; br = np.sort(np.r_[br, z[(z > br[0]) & (z < br[-1])]])
        d = np.diff(br); x = (br[:-1, None]+d[:, None]*(G4[0]+1)/2).ravel()+w0; P.append(B.c+B.a*np.stack([np.cos(x), np.sin(x)], 1)); W.append((B.a*d[:, None]*G4[1]/2).ravel())
    else:
        for V, T, L in zip(B.V, B.T, B.L):
            u0 = (m-V)@T; br = np.clip(u0+np.arange(-K, K+1)*H/4, 0, L); a = side(V); c = side(V+T*L)
            if a*c < 0: br = np.sort(np.r_[br, np.clip(L*a/(a-c), br[0], br[-1])])
            d = np.diff(br); k = d > 0; x = (br[:-1][k, None]+d[k, None]*(G4[0]+1)/2).ravel(); P.append(V+x[:, None]*T); W.append((d[k, None]*G4[1]/2).ravel())
    P = np.concatenate(P); W = np.concatenate(W); d = s.past(P, leaves)[0] if len(P) else np.zeros(0); up = side(P) > 0; D = np.array([W[k]@d[k] for k in (up, ~up)])/H**2
    G = np.zeros(2)
    for E, g, l in whole(s, b, whichsolid):
        z = np.maximum(g/H/reach, 1e-4); v = np.maximum(1-z, 0)/z**3*l/H/reach; e = side(E); a, c = e[:-1], e[1:]; k = (a > 0) == (c > 0); f = np.where(k, a > 0, np.where(a > 0, a, c)/np.where(k, 1, np.abs(a-c))); G += v@f, v@(1-f)
    r = 0.
    for k in (0, 1):
        v = max(s.flat(np.sqrt(D[k])/reach), low); r += 0. if v >= 1 else 1/(1/(1/v-1)+G[k])
    return r
def tau(s, cA, cB, leaves, ival, reach, low, whichsolid):
    d = cB-cA; L = np.hypot(*d); w = {}
    for b, B in enumerate(s.bodies):
        if B.outer: continue
        q = ival(cA, d/L, L, B)
        if q: w[b] = q[1]-q[0]
    s.ntau = getattr(s, 'ntau', 0)+1
    if not w or sum(w.values()) < 1e-9*L: s.nmiss = getattr(s, 'nmiss', 0)+1; return None
    r = sum(v/max(way(s, b, cA, cB, leaves, reach, low, whichsolid), 1e-12) for b, v in w.items())/sum(w.values()); return r/(1+r)          # solids one after the other: their resistances, by the length each takes of the way
