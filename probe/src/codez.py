import zpot
def _f(a): a.setdefault('patches', 0); return a
def rest(*x, **k): return _f(zpot.rest(*x, **k))
def path(*x, **k): return _f(zpot.path(*x, **k))
