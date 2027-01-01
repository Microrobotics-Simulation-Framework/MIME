"""places.py: where free bodies stand inside a step."""
import numpy as np
def even_way(F, q0, q1, u, free):
    """places at share u of a way: those nearest the straight one where every gap (all pairs, all walls) runs evenly from its start to its end, each judged on its own scale; turning runs evenly. free (n, 3): which motions are not told."""
    P = q0+u*(q1-q0); ix = [(b, k) for b in range(len(q0)) for k in (0, 1) if free[b, k]]
    if not ix: return P
    g0, g1 = F.gaps(q0), F.gaps(q1); g = g0+u*(g1-g0); err = lambda P: (F.gaps(P)-g)/g; e = err(P); h = min(1e-7, 1e-3*g.min())
    def moved(P, d): Q = P.copy(); [Q.__setitem__(i, Q[i]+z) for i, z in zip(ix, d)]; return Q
    for _ in range(30):
        J = np.stack([(err(moved(P, h*z))-err(moved(P, -h*z)))/(2*h) for z in np.eye(len(ix))], 1); d = -np.linalg.lstsq(J, e, rcond=1e-12)[0]; t = 1.
        while t > 1e-6:
            Q = moved(P, t*d); f = err(Q)
            if (f > -1).all() and f@f <= e@e*(1+1e-12): break
            t /= 2
        else: break
        P, e = Q, f
        if abs(t*d).max() < 1e-13+1e-9*g.min(): break
    return P
def even_rate(F, q0, q1, u, free, h=1e-4): return (even_way(F, q0, q1, u+h, free)-even_way(F, q0, q1, u-h, free))/(2*h)      # its slope in u
