"""tick.py: exclusive wall times of named parts, by wrapping functions; counts of what they did."""
import time, collections, numpy as np
T = collections.defaultdict(float); N = collections.defaultdict(float); ST = []
def wrap(f, name, after=None):
    def g(*a, **k):
        nm = name(*a, **k) if callable(name) else name; ST.append([nm, 0.]); t = time.perf_counter()
        try: r = f(*a, **k)
        finally:
            d = time.perf_counter()-t; n, inner = ST.pop(); T[n] += d-inner; N['calls '+n] += 1
            if ST: ST[-1][1] += d
        if after: after(r, *a, **k)
        return r
    return g
def patch(obj, attr, name, after=None): setattr(obj, attr, wrap(getattr(obj, attr), name, after))
def pardiso(cls):
    """phases: 12 order and factor, 33 solve; counts of the factor's entries and operations"""
    old = cls._call_pardiso
    def call(s, A, b):
        if s.phase in (11, 12, 13): s.iparm[17] = s.iparm[18] = -1
        k = 'spd' if s.mtype == 2 else 'unsym'; nm = {12: 'factor ', 13: 'factor ', 33: 'solve ', 22: 'factor '}.get(s.phase, 'other ')+k
        r = wrap(old, nm)(s, A, b)
        if s.phase in (12, 13): N['rows '+k] = A.shape[0]; N['nnz '+k] = A.nnz; N['lu nnz '+k] = int(s.iparm[17]); N['Mflop sum '+k] += int(s.iparm[18]); N['Mflop one '+k] = int(s.iparm[18])
        return r
    cls._call_pardiso = call
def take():
    o = dict(t=dict(T), n=dict(N)); T.clear(); N.clear(); return o
