"""go.py: j2.py unchanged, with more scenes and a second direct solve recorded beside its reference"""
import os, sys, numpy as np
import cases, own
def _needs(): import j2
r0, m0 = cases.radius, cases.make
cases.radius = lambda n: own.radius(n) if n[0] in 'yvu' else r0(n)
cases.make = lambda n: own.on_region(int(n[2:])) if n[0] == 'u' else own.rig(n) if n[0] in 'yv' else m0(n)
s = open('j2.py').read(); os.makedirs(sys.argv[1], exist_ok=True)
for a, b in (("def scene(name):\n", "def scene(name):\n    if name[:5] in ('th:Q:', 'th:C:', 'th:W:', 'th:P:'): return own.box(name)\n"), ("            U, inf = truth(Y, P, A, lev, f, *d)\n", "            U, inf = truth(Y, P, A, lev, f, *d)\n            inf['own'] = own.check(Y, A, lev, f, d, U)\n")):
    assert s.count(a) == 1, a; s = s.replace(a, b)
exec(compile(s, 'j2.py', 'exec'), dict(__name__='__main__', own=own))
