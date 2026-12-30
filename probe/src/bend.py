"""bend.py: how much the rest of an outline of straight sides bends, seen from places ON it (plane, numpy only).
E = integral over the other sides of ds / r^2 - 1/a - 1/b (a, b: ways to the ends of the own side); never negative; 0 on a straight line.
T = 1/(2 pi) integral over the other sides of (2 r.n / r^2)^2 ds; 1/R on a circle.
1 / ell = 4/pi E + T: ball R, slot or sheet w / 5, square corner .81 of the way to it."""
import math, numpy as np
np.seterr(divide="ignore", invalid="ignore")
def ints(u0, u1, p):                                 # integrals from u0 to u1 of du/(u^2+p^2), and of 1, u, u^2 over (u^2+p^2)^2
    lo = np.minimum(np.abs(u0), np.abs(u1)); line = (np.abs(p) < 1e-5*lo) & (u0*u1 > 0); P = np.where(line, 1., np.where(np.abs(p) < 1e-300, 1e-300, p)); a = np.where(line, u0, 1.); b = np.where(line, u1, 2.); D0, D1 = u0*u0+p*p, u1*u1+p*p; D0, D1 = np.maximum(D0, 1e-300), np.maximum(D1, 1e-300)
    F = np.arctan2(P*(u1-u0), P*P+u0*u1)/P; G = u1/D1-u0/D0
    return np.where(line, 1/a-1/b, F), np.where(line, (a**-3-b**-3)/3, (G+F)/(2*P*P)), np.where(line, (a**-2-b**-2)/2, (1/D0-1/D1)/2), np.where(line, 1/a-1/b, (F-G)/2)
def bend(P, X, N, own, Q=None, most=200000):
    """sides P to Q (default: the closed outline P), X places on them, N unit normals there, own the side each lies on -> E, T"""
    e = (np.roll(P, -1, 0) if Q is None else Q)-P; L = np.hypot(*e.T); e = e/L[:, None]; m = np.stack([e[:, 1], -e[:, 0]], 1); E, T = np.zeros(len(X)), np.zeros(len(X))
    for q in np.array_split(np.arange(len(X)), len(X)*len(L)//most+1):
        r = P[None]-X[q, None]; u0 = (r*e).sum(2); p = (r*m).sum(2); i = np.arange(len(q)); o = own[q]; a, b = -u0[i, o], L[o]+u0[i, o]; A = p*(N[q]@m.T); B = N[q]@e.T; F, I0, I1, I2 = ints(u0, u0+L, p); t = 4*(A*A*I0+2*A*B*I1+B*B*I2); F[i, o] = 0; t[i, o] = 0; E[q] = F.sum(1)-1/a-1/b; T[q] = t.sum(1)/(2*math.pi)
    return np.maximum(E, 0), T
def outer(Ps):
    """sides (from, to) of the outline round several joined outlines: each side without what another covers"""
    A, B = [], []
    for i, P in enumerate(Ps):
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(b-a)); e = (b-a)/L; keep = [(0., L)]
            for j, R in enumerate(Ps):
                if j == i: continue
                for c, d in zip(R, np.roll(R, -1, 0)):
                    q = np.array([c-a, d-a]); n = np.abs(q@[e[1], -e[0]]).max(); u = np.sort(q@e)
                    if n < 1e-9*(1+L): keep = [k for p, r in keep for k in ((p, min(r, u[0])), (max(p, u[1]), r)) if k[1]-k[0] > 1e-9]
            A += [a+p*e for p, r in keep]; B += [a+r*e for p, r in keep]
    return np.array(A), np.array(B)
