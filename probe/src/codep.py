import present
def _f(a): a.setdefault('patches', None); return a
def rest(*x, **k): return _f(present.rest(*x, **k))
def path(*x, **k): return _f(present.path(*x, **k))
