"""old scenes (a dict of stuffs with numbers) -> materials with laws. Scene side, not core. solve() has the old interface."""
import numpy as np, core
from core import Field
from laws.viscosity import Viscosity
from laws.drag import Drag
from laws.inertia import Inertia
from laws.volume import Volume
from laws.given import Given
def push(l): f, A, c = np.array(l['f0']), np.array(l['A']), np.array(l['c']); return lambda q: (f+(q.x-c)@A.T).T
def material(m, told=False):
    """laws of one stuff; a stuff without shear number moves in one piece"""
    L = []
    if m['mu'] is not None:
        L.append(Viscosity(m['mu'], m['n'], m['g0']))
        if m['k']: L.append(Drag(m['k']))
        if m['lam'] is not None: L.append(Volume(m['lam']))
        if m['rate']: L.append(Given('volume rate', m['rate']))
    if m['rho'] and not told: L.append(Inertia(m['rho']))
    return L
def convert(sc):
    laws = [[x for x in material(dict(sc['fluid'], lam=None, rate=0.))]]+[material(b['mat'], g is not None) for b, g in zip(sc['bodies'], sc['given'])]; m = len(sc['loads']); faces = {}
    for c, l in [*enumerate(sc['loads']), *((None, l) for l in sc['drive'])]:
        if 'side' in l: faces.setdefault(l['side'], []).append(Given('force', (lambda p: lambda q: -p*q.n.T)(l['p']), c))
        else: laws[l['body']+1].append(Given('force', push(l), c))
    hold = {('stuff', k+1): 'move' if g is None else ('move', tuple(g)) for k, (b, g) in enumerate(zip(sc['bodies'], sc['given'])) if b['mat']['mu'] is None}
    return dict(room=sc['room'], ends=sc['open'], polys=[b['poly'] for b in sc['bodies']], laws=laws, fields=[Field('v', 'flow', ('force',), hold, net='volume rate')], rate=sc['a'], cases=m, faces=[(('side', i), 0, L) for i, L in faces.items()])
class Old:
    warn = False; mark = 0.
    def __init__(o, a, sc):
        s = a.sp; m = s.m; z = a.Z[:, -1]; o.a = a; o.P = a.F[:, :m].T@a.Z[:, :m]; W = z@(s.now@z)
        for l, (t, c) in a.T.items(): W -= z@t if isinstance(l, Inertia) else 2*z@t-c
        o.W = float(W); o.F = np.zeros((s.nb, 3)); b = s.F['v']
        for k, g in enumerate(sc['given']):
            if g is not None: c = b.col(('r', k+1)); o.F[k] = a.pull[c:c+3]
        o.info = dict(unknowns=s.N, points=s.npt, stored=int(np.count_nonzero(s.K)+s.N)//2, told=len(b.tz), nodes=len(b.at))
    def flow(o, X): return o.a.value('v', X)
def solve(sc, h=1., off=(.37, .21), old=None): return Old(core.solve(convert(sc), h, off, old.a if old is not None else None), sc)
