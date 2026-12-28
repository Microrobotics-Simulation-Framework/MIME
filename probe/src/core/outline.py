"""outlines of a scene: corner points merged, sides split where outlines meet, the loop of sides round each stuff. Stuff 0 fills the room round the others."""
import math, numpy as np
TOL = 1e-9
def mul(a, b): return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def inv(a): u = 1/a[0]; f1 = -u*u; f2 = 2*u**3; return np.stack([u, f1*a[1], f1*a[2], f2*a[1]**2+f1*a[3], f2*a[1]*a[2]+f1*a[4], f2*a[2]**2+f1*a[5]])
def cr(a, b): return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
def cen(P): q = np.roll(P, -1, 0); c = cr(P, q); return ((P+q)*c[:, None]).sum(0)/(3*c.sum())
def inpoly(X, P):
    c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)): m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
def segd(X, a, b): t = np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1); return np.hypot(*(X-a-t[:, None]*(b-a)).T)
class Loop: pass
class Geo:
    """side[(a, b)]: the stuff on the left of the directed side a -> b; -1 beyond the room. rside[(a, b)]: number of the room's side"""
    def __init__(s, room, polys):
        s.room = room = np.array(room, float); s.B = B = [np.array(p, float) for p in polys]; allp = np.concatenate([room]+B); key = np.arange(len(allp)); s.nb = len(B)
        for i in range(1, len(allp)):
            j = np.flatnonzero(np.hypot(*(allp[:i]-allp[i]).T) < TOL)
            if len(j): key[i] = key[j[0]]
        u, ix = np.unique(key, return_inverse=True); s.V = V = allp[u]; side = s.side = {}; at = 0; s.rside = {}; s.next = {}
        def split(a, b):
            d = V[b]-V[a]; L = np.hypot(*d); y = V-V[a]; t = y@d/L; o = np.flatnonzero((abs(cr(y, d))/L < TOL) & (t > TOL) & (t < L-TOL)); c = [a, *o[np.argsort(t[o])], b]; return list(zip(c[:-1], c[1:]))
        for k, P in enumerate([room]+B):
            m = ix[at:at+len(P)]; at += len(P)
            for i in range(len(P)):
                for a, b in split(m[i], m[(i+1) % len(P)]):
                    a, b = int(a), int(b)
                    if k == 0: side.setdefault((a, b), 0); side[(b, a)] = -1; s.rside[(a, b)] = s.rside[(b, a)] = i; s.next[a] = b
                    else: side[(a, b)] = k; side.setdefault((b, a), 0)
        s.touch = {}
        for a, b in side: s.touch.setdefault(a, []).append((a, b)); s.touch.setdefault(b, []).append((a, b))
        s.loops = [s.around(r) for r in range(s.nb+1)]
    def around(s, r):
        """closed loops of directed sides with stuff r on the left, the largest first"""
        V = s.V; E = np.array([e for e, x in s.side.items() if x == r], int); out = {}; nxt = {}; ang = lambda a, b: math.atan2(cr(a, b), a@b)
        for k, (a, b) in enumerate(E): out.setdefault(a, []).append(k)
        for k, (a, b) in enumerate(E): g = V[a]-V[b]; c = [((-ang(g, V[E[j][1]]-V[b])) % (2*math.pi), j) for j in out[b]]; nxt[k] = (min(c) if len(c) > 1 else c[0])[1]
        left = dict.fromkeys(range(len(E))); loops = []
        while left:
            k = next(iter(left)); L = []
            while k in left: del left[k]; L.append(tuple(int(x) for x in E[k])); k = nxt[k]
            loops.append(L)
        ar = lambda P: .5*float(cr(P, np.roll(P, -1, 0)).sum()); loops.sort(key=lambda L: -ar(V[[e[0] for e in L]])); return loops
    def where(s, X):
        o = np.zeros(len(X), int)
        for k, P in enumerate(s.B): o[inpoly(X, P)] = k+1
        return o
