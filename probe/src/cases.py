"""Places: room 8 x 8 (walls on lattice lines when off = 0) unless said; a case gives (scene, poses, lattice corner, speeds of each body)."""
import numpy as np
from iface import scene, wall, rect, box, disc
R8 = wall(rect(0, 0, 8, 8)); O = np.zeros(2); OFF = np.array([.37, .21])
def one(s, off=O): return scene('t', 't', R8, [s]), np.zeros((1, 3)), off, (1., .5, 0.)
def two(g, x=2.13, y=3.37): return scene('t', 't', R8, [box((x+.75, y+.5), 1.5, 1.), box((x+2.25+g, y+.5), 1.5, 1., 0., 1)]), np.zeros((2, 3)), O, (1., .5, 0., 0., 0., 0.)
CASE = dict(a=lambda: one(box((4.13, 3.87), 2, 1)), on=lambda: one(box((4., 3.5), 2, 1)), b=lambda: one(box((4.41, 4.22), 2, 1)), wa=lambda: one(box((4.13, 3.87), 2, 1), OFF), won=lambda: one(box((4., 3.5), 2, 1), OFF), wb=lambda: one(box((4.41, 4.22), 2, 1), OFF),
            ta=lambda: one(box((4.13, 3.87), 2, 1, .3)), tb=lambda: one(box((4.41, 4.22), 2, 1, .7)), da=lambda: one(disc((4.13, 3.87), .8)), db=lambda: one(disc((4.41, 4.22), .8)), don=lambda: one(disc((4., 4.), .8)),
            pa=lambda: one(box((4.13, 3.87), 2.2, .05)), pb=lambda: one(box((4.41, 4.22), 2.2, .05, .4)), pon=lambda: one(box((4., 4.), 2.2, .05)), qa=lambda: one(box((4.13, 3.87), 2.2, .3)), qb=lambda: one(box((4.41, 4.22), 2.2, .3, .4)))
for _g in (.05, .3, .7, 1.2): CASE['n%g' % _g] = (lambda g: lambda: two(g))(_g)
for _t in (.05, .1, .2, .5): CASE['t%g' % _t] = (lambda t: lambda: one(box((4.13, 3.87), 2.2, t)))(_t)
