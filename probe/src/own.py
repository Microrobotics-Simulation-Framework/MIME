"""builder's own scenes, a few a group"""
from iface import *


def own():
    room = lambda x=9., y=6., e=(): wall(rect(0, 0, x, y), ends=e); o = []; add = lambda *a, **k: o.append(scene(*a, **k)); V = lambda *v: dict(v=list(map(float, v)))
    for g in (.01, .001): add('o-box%g' % g, 'films', room(), [box((4.6, .7 + g), 2.2, 1.4)], [V(1, 0, 0)], 100., [(4.6, g / 2)])
    add('o-tilt', 'films', room(), [poly([[-1.2, -.6], [1.1, -.75], [1.3, .5], [-.9, .8]], 0, (4.3, .80), .03)], [V(0, -.2, .3)], 30.)
    add('o-stack', 'films', room(), [disc((4.1, .92), .9), box((4.3, 2.35 + .003), 2., 1., 0., 1)], [V(1, 0, 0), V(-1, 0, 0)], 30.)
    for g in (.01, .001): add('o-comb%g' % g, 'slots', room(), [comb((4.4, .85 + g), 4, .25, .2, 1.2, .5)], [V(0, -1, 0)], 100., [(4.175, .2), (4.175, .8), (4.625, .4)])
    add('o-mouth', 'slots', ledges(9, 6, [(5., 5.1, 2.6, 'low'), (5.03, 5.23, 3.33, 'up')]), [box((3.6, 2.7), 1.1, .9, .5)], [V(1, 0, 0)], 10., [(5.1, 2.63)])
    add('o-wedge', 'edges', room(), [poly([[-1.6, -.1], [1.1, -.5], [1.1, .5]], 0, (4.2, 2.6), .7)], [V(.7, .5, .3)], 100.)
    add('o-plate', 'thin', room(), [box((4.4, 2.7), 2.6, .03, .5)], [V(.5, 1, 0)], 100.)
    add('o-fence', 'thin', ledges(9, 6, [(5.4, 5.42, 6., 'low')]), [box((4.3, 2.8), 1.2, 1.2, .4)], [V(1, 0, 0)], 10., [(5.6, 3.)])
    add('o-close', 'closing', ledges(9, 6, [(5.6, 5.9, 3.1, 'low')]), [box((4.4, 2.4), 1.7, 1.1, .1)], [V(1, 0, 0)], 100.)
    add('o-birth', 'births', ledges(9, 6, [(4.7, 4.95, 2.6, 'low')]), [box((3.3, 3.15), 2.2, 1.)], [V(1, 0, 0)], 100.)
    add('o-side', 'births', room(), [box((3.55, 2.9), 1.5, 1.6)], [V(1, 0, 0)], 100.)
    add('o-long', 'long', room(), [box((4.5, 3.), 2., .4, .2)], [dict(v=[0., 0., 1.], a=[1.3, .7, 0.], om=.8, ph=0.)], 30.)
    add('o-rotor', 'rotor', room(9., 3., [LEFT(3.), RIGHT(9., 3.)]), [rotor((4.4, 1.5), 5, .35, 1.42, .1, .2)], [V(0, 0, .7)], 30.)
    add('o-posts', 'posts', ledges(9, 6, [(4.5, 4.56, 2.4, 'low'), (4.5, 4.56, 2.5, 'up')]), [disc((4., 2.93), .5)], [V(1, 0, 0)], 30.)
    add('o-ring', 'many', room(), [frame((3.1, 3.2), 2.2, 2.2, 1.3, 1.5, .2), box((3.1, 3.2), .6, .5, .6, 1), disc((6., 2.), .7, 2), box((6.1, 4.2), 1., .7, .2, -1)], [V(.5, 0, 0), V(.5, .2, 0), V(-.5, 0, 0)], 30.)
    add('o-open', 'many', room(9., 4., [LEFT(4.), RIGHT(9., 4.)]), [disc((3.2, 2.7), .7), box((5.6, 1.4), 1.3, .5, -.4, 1), box((4.4, .7), .5, .4, .3, -1)], [V(0, 1, 0), V(0, 0, 1)], 30.)
    add('o-free', 'many', room(), [disc((4.1, .8), .5), box((4.5, 2.), 1.2, .5, .2, 1)], [dict(free=dict(mass=1., inertia=.12, load=[0., -1., 0.])), dict(free=dict(mass=.8, inertia=.1, load=[0., -.8, 0.]))], 1.)
    for g in (.1, .01, .001, 1e-4):          # a plate one cell wide between posts, films on lattice lines; two teeth between three; three loose plates a cell apart
        e = g / 2; add('o-pist%g' % g, 'chain', ledges(9, 6, [(3., 4 - e, 3., 'low'), (5 + e, 6., 3., 'low')]), [box((4.5, 1.8), 1 - g, 1.6)])
        add('o-pile%g' % g, 'chain', ledges(9, 6, [(2., 3 - e, 3., 'low'), (6 + e, 7., 3., 'low')]), [box((3.5 + i, 1.8 + .1 * i), 1 - g, 1.6, 0., i) for i in range(3)])
        t = 1 - g; add('o-fing%g' % g, 'chain', ledges(9, 6, [(2., 3 - e, 3., 'low'), (4 + e, 5 - e, 3., 'low'), (6 + e, 7., 3., 'low')]), [comb((4.5, 2.4), 2, t, 1 + g, 2.2, .6)])
    return {s['name']: s for s in o}


if __name__ == '__main__':
    for k, s in own().items(): print(k, check(s, np.linspace(0, .3, 4) if not any(free(s)) and s['rho'] else (0.,)))
