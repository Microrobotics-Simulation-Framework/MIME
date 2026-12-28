"""Carrying along paths: where matter at X stood before, found by following a flow that at every moment keeps volume and touches every outline where it is then.
Two paths never meet, so every point of the new room has one old place in its own matter. Only the tracing error is left: stretches of time are halved, point by point, until the place stands still. Anything else stops the run."""
import numpy as np, leanb as L
class Miss(RuntimeError): pass
def follow(X, f, t1, t0, tol=1e-4, most=30):
    """f(X, t): speed. Places at t0 of what is at X at t1; 3-stage rule with its own error (Bogacki and Shampine 1989). A stretch of time is halved, for the points that need it, until that error is under tol"""
    X = np.asarray(X, float); follow.looks = len(X); follow.level = 0; follow.per = np.ones(len(X))
    if not np.isfinite(X).all(): raise Miss('a place that is not a number')
    def go(Y, t, g, k1, lev, who):
        k2 = f(Y-g/2*k1, t-g/2); k3 = f(Y-.75*g*k2, t-.75*g); Z = Y-g/9*(2*k1+3*k2+4*k3); k4 = f(Z, t-g); e = abs(g)*np.abs(-5/72*k1+k2/12+k3/9-k4/8).max(1); follow.looks += 3*len(Y); follow.per[who] += 3; follow.level = max(follow.level, lev); todo = np.flatnonzero(~(e <= tol))      # not a number: never good
        if len(todo):
            if lev >= most: raise Miss('%d places do not stand still after %d halvings (first at %s)' % (len(todo), most, Y[todo[0]]))
            a, ka = go(Y[todo], t, g/2, k1[todo], lev+1, who[todo]); Z[todo], k4[todo] = go(a, t-g/2, g/2, ka, lev+1, who[todo])
        return Z, k4
    return go(X, t1, t1-t0, f(X, t1), 0, np.arange(len(X)))[0]
def depth(X, P): return np.min([[L._pq(*x, *a, *b) for a, b in zip(P, np.roll(P, -1, 0))] for x in X], 1) if len(X) else np.zeros(0)
def check(X0, P, tol=1e-3):
    """feet of the filler must lie in the room and in no body"""
    if not np.isfinite(X0).all(): raise Miss('a foot that is not a number')
    bad = 0.; n = 0
    for i, p in enumerate(P):
        m = L.inpoly(X0, p) != (i == 0)
        if m.any(): d = depth(X0[m], p); bad = max(bad, float(d.max())); n += int((d > tol).sum())
    if n: raise Miss('%d feet in the wrong matter, deepest %.1e' % (n, bad))
    return bad
