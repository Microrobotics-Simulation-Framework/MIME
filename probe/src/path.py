"""Carrying along paths: where matter at X stood before, found by following a flow that at every moment keeps volume and touches every outline where it is then.
Two paths never meet, so every point of the new room has one old place in its own matter. Only the tracing error is left: stretches of time are halved, point by point, until the place stands still. Anything else stops the run."""
import numpy as np, leanb as L
class Miss(RuntimeError): pass
def follow(X, f, t1, t0, tol=1e-6, most=24):
    """f(X, t): speed. Places at t0 of what is at X at t1; 4-stage rule. A stretch of time is halved, for the points that need it, until one step and two half steps agree"""
    X = np.asarray(X, float); follow.looks = 0; follow.level = 0
    if not np.isfinite(X).all(): raise Miss('a place that is not a number')
    def one(Y, t, g): follow.looks += 4*len(Y); a = f(Y, t); b = f(Y-g/2*a, t-g/2); c = f(Y-g/2*b, t-g/2); d = f(Y-g*c, t-g); return Y-g/6*(a+2*b+2*c+d)
    def go(Y, t, g, lev, big):
        big = one(Y, t, g) if big is None else big; h = one(Y, t, g/2); two = one(h, t-g/2, g/2); ok = np.abs(two-big).max(1) <= tol; todo = np.flatnonzero(~ok); follow.level = max(follow.level, lev)         # not a number: never ok
        if len(todo):
            if lev >= most: raise Miss('%d places do not stand still after %d halvings (first at %s)' % (len(todo), most, Y[todo[0]]))
            two[todo] = go(go(Y[todo], t, g/2, lev+1, h[todo]), t-g/2, g/2, lev+1, None)
        return two
    return go(X, t1, t1-t0, 0, None)
def depth(X, P): return np.min([[L._pq(*x, *a, *b) for a, b in zip(P, np.roll(P, -1, 0))] for x in X], 1) if len(X) else np.zeros(0)
def check(X0, P, tol=1e-5):
    """feet of the filler must lie in the room and in no body"""
    if not np.isfinite(X0).all(): raise Miss('a foot that is not a number')
    bad = 0.; n = 0
    for i, p in enumerate(P):
        m = L.inpoly(X0, p) != (i == 0)
        if m.any(): d = depth(X0[m], p); bad = max(bad, float(d.max())); n += int((d > tol).sum())
    if n: raise Miss('%d feet in the wrong matter, deepest %.1e' % (n, bad))
    return bad
