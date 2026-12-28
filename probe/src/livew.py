"""the same drag law written the way core/law.py invites (live = True, weight read from the present answer) against the way that works (again + a row of weight 0)"""
import numpy as np, core, kit
from core import Field, Law, Row
from laws.viscosity import Viscosity
from laws.conduct import Conduct
from laws.given import Given
from mine.clog import Clog
class Plainly(Law):
    role = 'dissipation'; live = True
    def __init__(s, k, b, c): s.k, s.b, s.c = k, b, c
    def scale(s, rate): return {'v': (s.k, 0.)}
    def rows(s, q): return [Row({'v': A}, s.k*np.exp(s.b*q.now(s.c))) for A in q.value('v')]
S = kit.Scene(12, 'box', .15); ENDS = {('side', 3): ('one', 'left', 0.), ('side', 1): ('one', 'right', 1.)}
for name, l in (('works', Clog(50., 3., 'C')), ('as invited', Plainly(50., 3., 'C')), ('b = 0', Clog(50., 0., 'C'))):
    o = core.solve(dict(room=S.room, polys=[S.P], laws=[[Viscosity(1.), Conduct(1., 'C')], [Viscosity(1.), Conduct(4., 'C'), l, Given('force', lambda q: np.stack([1+0*q.w, 0*q.w]))]], fields=[Field('v', 'flow', ('force',)), Field('C', 'plain', (), ENDS)]), 1., tuple(S.shift)); kit.say(dict(law=name, work=float(o.F[:, -1]@o.Z[:, -1]), loops=o.sp.loops, left=o.sp.left))
