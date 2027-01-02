"""places.py: where free bodies stand inside a step."""
import numpy as np
SMALL = 1e-3
def even_way(F, q0, q1, u, free):
    """places at share u of a way: those nearest the straight one where every gap (all pairs, all walls) runs evenly from its start to its end, each judged on its own scale; turning runs evenly. free (n, 3): which motions are not told."""
    P = q0+u*(q1-q0); ix = [(b, k) for b in range(len(q0)) for k in (0, 1) if free[b, k]]
    if not ix: return P
    g0, g1 = F.gaps(q0), F.gaps(q1); g = g0+u*(g1-g0); B, K = np.array(ix).T; err = lambda P: (F.gaps(P)-g)/g; e = err(P)
    for _ in range(30):
        d = -np.linalg.lstsq(F.slopes(P)[0][:, B, K]/g[:, None], e, rcond=1e-12)[0]; t = 1.
        while t > 1e-6:
            Q = P.copy(); Q[B, K] += t*d; f = err(Q)
            if (f > -1).all() and f@f <= e@e*(1+1e-12): break
            t /= 2
        else: break
        P, e = Q, f
        if abs(t*d).max() < 1e-13+1e-9*g.min(): break
    return P
def even_rate(F, q0, q1, u, free, h=1e-4): return (even_way(F, q0, q1, u+h, free)-even_way(F, q0, q1, u-h, free))/(2*h)      # its slope in u
def turned(F, q0, q1, q):
    """T: the speeds of the whole way as read at the places q on it: the least change of them (near gaps first) with which every gap opens at the way's own mean rate. A pair that only travels together stays as it is."""
    n = len(q); g = F.gaps(q); J, who = F.slopes(q); J = J.reshape(len(g), -1); d = q1-q0; lack = F.gaps(q1)-F.gaps(q0)-J@d.ravel(); D = np.zeros_like(J); r2 = [2*b.J/b.A for b in F.B[1:] if not b.soft]
    for k, (i, j) in enumerate(who):
        v = np.zeros((n, 3)); v[i, :2] = d[i, :2]-(d[j, :2] if j >= 0 else 0); v[i, 2] = r2[i]*d[i, 2]
        if j >= 0: v[j, :2] = -v[i, :2]; v[j, 2] = r2[j]*d[j, 2]
        m = (v*d).sum(); D[k] = (lack[k]/m if m > 1e-30 else 0.)*v.ravel()
    w = np.tile([1., 1., 0.], n); w[2::3] = np.sqrt(2/np.array(r2)); A = J/g[:, None]/w; c = SMALL/g.max()          # turning counted at the body's own radius; a slope under SMALL moves (almost) no gap and is given (almost) nothing to do, smoothly
    return np.eye(3*n)+np.linalg.lstsq(np.concatenate([A, c*np.eye(3*n)]), np.concatenate([D/g[:, None], np.zeros((3*n, 3*n))]), rcond=None)[0]/w[:, None]
def three(g0, g1):
    """a mean over a way from three places, the start, one between, the end: exact for the powers 0, -1/2, -3/2 of a gap that runs evenly (the gap that changes most) -> share of the way of the middle one, weights"""
    k = abs(np.log(g0/g1)).argmax(); q = g0[k]/g1[k]; r = np.sqrt(q)
    if abs(q-1) < 1e-3: return .5, np.array([1, 4, 1])/6
    g = np.array([q, r, 1.]); return (q-r)/(q-1), np.linalg.solve(np.stack([g**0, g**-.5, g**-1.5]), [1., 2/(r+1), 2/(r*(r+1))])
