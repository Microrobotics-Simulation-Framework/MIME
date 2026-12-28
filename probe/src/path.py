"""Carrying along paths: where matter at X stood before, found by following a flow that at every moment keeps volume and touches every outline where it is then.
Two paths never meet, so every point of the new room has one old place in its own matter. Only the tracing error is left: stretches of time are halved, point by point, until the place stands still. Anything else stops the run."""
import numpy as np, leanb as L
class Miss(RuntimeError): pass
def own(polys):
    """polys(t): room and bodies at time t -> which places lie in the filler then"""
    def g(X, t): P = polys(t); return np.all([L.inpoly(X, p) == (i == 0) for i, p in enumerate(P)], 0)
    return g
def follow(X, f, t1, t0, own, tol=1e-4, most=40):
    """f(X, t): speed. Places at t0 of what is at X at t1; 3-stage rule with its own error (Bogacki and Shampine 1989). A stretch of time is halved, for the points that need it, until that error is under tol AND no look on the way, nor the end, lies outside the matter's own room at that moment (own): a path never leaves it, so such a piece is too long"""
    X = np.asarray(X, float); follow.looks = len(X); follow.level = 0; follow.per = np.ones(len(X))
    if not np.isfinite(X).all(): raise Miss('a place that is not a number')
    if not own(X, t1).all(): raise Miss('%d places start outside their matter' % (~own(X, t1)).sum())
    def go(Y, t, g, k1, lev, who):
        k2 = f(Y-g/2*k1, t-g/2); k3 = f(Y-.75*g*k2, t-.75*g); Z = Y-g/9*(2*k1+3*k2+4*k3); k4 = f(Z, t-g); e = abs(g)*np.abs(-5/72*k1+k2/12+k3/9-k4/8).max(1); follow.looks += 3*len(Y); follow.per[who] += 3; follow.level = max(follow.level, lev); todo = np.flatnonzero(~((e <= tol) & own(Y-g/2*k1, t-g/2) & own(Y-.75*g*k2, t-.75*g) & own(Z, t-g)))      # not a number: never good
        if len(todo):
            if lev >= most: raise Miss('%d places do not stand still after %d halvings (first at %s)' % (len(todo), most, Y[todo[0]]))
            a, ka = go(Y[todo], t, g/2, k1[todo], lev+1, who[todo]); Z[todo], k4[todo] = go(a, t-g/2, g/2, ka, lev+1, who[todo])
        return Z, k4
    return go(X, t1, t1-t0, f(X, t1), 0, np.arange(len(X)))[0]
