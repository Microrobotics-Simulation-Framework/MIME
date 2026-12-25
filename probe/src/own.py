"""open practice scenes of the builder, seeded, one generator a kind; never the scored ones"""
import numpy as np
from iface import *
KINDS = ('films', 'slots', 'edges', 'thin', 'closing', 'births', 'long', 'rotor', 'posts', 'many')
def draw(kind, j, seed, path=False):
    r = np.random.default_rng([seed, KINDS.index(kind), j, 77 if path else 0]); U = r.uniform; lg = lambda a, b: float(np.exp(U(np.log(a), np.log(b)))); room = wall(rect(0, 0, 9, 6)); c = (U(3.5, 5.5), U(2.5, 3.5)); p = None; pr = []; tr = 1.; rho = 100. if r.random() < .5 else 10.
    one = lambda at: [box(at, U(.8, 2.4), U(.6, 1.4), U(0, 3)), disc(at, U(.4, 1.)), poly(rect(-.7, -.6, .8, .5), 0, at, U(0, 6))][int(r.integers(3))]
    if kind == 'films':
        g = lg(.01 if path else .001, .1); k = j % 3; a = U(.5, 1.2); p = [dict(v=[1., 0., 0.])]; tr = .5
        if k == 0: b = [disc((c[0], a+g), a)]; pr = [(c[0], g/2)]
        elif k == 1: b = [box((c[0], .5*a+g), 2*a, a, 0.)]; pr = [(c[0], g/2)]
        else: b = [box((c[0], 2.), 2.4, .8, .15), disc((c[0], 2.4+a+g+.35), a, 1)]; p = [dict(v=[0., 0., 0.]), dict(v=[1., 0., 0.])]
        w = room
    elif kind == 'slots': g = lg(.01, .4); t = U(.03, .8); x = U(4, 5); m = U(2, 4); w = ledges(9, 6, [(x, x+t, m, 'low'), (x+U(-.1, .1) if j % 2 else x, x+t+(U(0, .1) if j % 2 else 0), 6-m-g, 'up')]); b = [one((2.2, 3.))]; pr = [(x+t/2, m+g/2)]; p = [dict(v=[-1., .3, 0.])]; tr = .5
    elif kind == 'edges': q = np.radians(U(7, 50)); L = U(1.2, 2.2); b = [poly([[0, 0], [L, -L*np.tan(q/2)], [L, L*np.tan(q/2)]], 0, c, U(0, 6)) if j % 3 else box(c, U(.8, 2), U(.5, 1.5), U(0, 3) if j % 2 else 0.)]; w = room; p = [dict(v=[1., .4, .4])]; tr = .6
    elif kind == 'thin':
        k = j % 3; t = lg(.01, .1); w = room; p = [dict(v=[.7, .7, 0.])]; tr = .5
        if k == 0: b = [box(c, U(1.4, 3), t, U(0, 3))]
        elif k == 1: b = [comb(c, int(r.integers(2, 5)), lg(.02, .1), U(.2, .5), U(.6, 1.2), .25, U(0, 3))]
        else: x = U(5, 6); w = ledges(9, 6, [(x, x+t, 6., 'low')]); b = [one((x-1.9, 3.))]; p = [dict(v=[-1., 0., 0.])]
    elif kind == 'closing':
        g = lg(.002, .4); w = room; p = [dict(v=[0., -1., 0.])]
        if path: g = .2; tr = .17
        if j % 2: b = [box((c[0], .5+g+.3), 1.6, 1., 0. if j % 4 == 1 else .1)]; b[0] = box((c[0], .5+g+(0 if j % 4 == 1 else .8*np.sin(.1))), 1.6, 1., 0. if j % 4 == 1 else .1)
        else: b = [disc((c[0], 2.6+g), .6), box((c[0], 1.6), 1.8, .8, 0., 1)]; p = [dict(v=[0., -1., 0.]), dict(v=[0., 0., 0.])]
    elif kind == 'births':
        t = U(.05, .3); H = U(1.8, 2.6); g = U(.05, .2); w = ledges(9, 6, [(5., 5.+t, H, 'low')]); b = [box((3.6, H+g+.45), 2.2, .9, 0.) if j % 2 else box((3.6, H+g+.3), 2.2, .06, 0.)]; p = [dict(v=[1., 0., 0.])]; tr = .8
    elif kind == 'long': b = [box((4.5, 3.), 1.6, .4, U(0, 3))]; w = room; p = [dict(v=[0., 0., 1.], a=[1.2, .8, 0.], om=.7, ph=U(0, 6))]; tr = 6.
    elif kind == 'rotor': n = int(r.integers(3, 7)); t = U(.05, .2); g = U(.03, .15); w = wall(rect(0, 0, 9, 3), ends=[LEFT(3.), RIGHT(9., 3.)] if j % 2 else ()); b = [rotor((4.5, 1.5), n, .45, 1.5-g, t, U(0, 1))]; p = [dict(v=[0., 0., .7])]; tr = .6
    elif kind == 'posts': g = U(.03, .2); a = U(.4, .7); t = U(.03, .15); x = 4.6; w = ledges(9, 6, [(x, x+t, 3-a-g, 'low'), (x, x+t, 3-a-g, 'up')]); b = [disc((x-a-.3 if path else x-U(-.3, .3), 3.), a)]; p = [dict(v=[1., 0., 0.])]; tr = .7
    else:
        k = j % 5; w = room; tr = .5
        if k == 0: b = [frame((3.2, 3.), 2.6, 2.4, 1.6, 1.5, U(0, 1)), disc((3.2, 3.), U(.3, .6), 1), cup((6.6, 2.8), 1.6, 1.5, U(.06, .2), U(0, 3), 2)]; p = [dict(v=[.5, 0., 0.]), dict(v=[.5, 0., 0.]), dict(v=[-.5, 0., 0.])]
        elif k == 1: b = [disc((2., 1.5), .7), box((4.6, 2.), 1.4, .5, U(0, 3), 1), disc((6.8, 3.8), .8, 2), box((3.6, 4.4), 1.2, .8, U(0, 3), 3)]; p = [dict(v=[.8, .3, 0.]), dict(v=[0., .5, .5]), dict(v=[-1., 0., 0.]), dict(v=[0., -.4, .3])]
        elif k == 2: w = wall(rect(0, 0, 9, 4), ends=[LEFT(4.), RIGHT(9., 4.)]); b = [disc((3., 1.4), .6), box((5.8, 2.6), 1.2, .5, U(0, 3), 1), box((4.6, .8), .4, .4, .2, -1)]; p = [dict(v=[1., 0., 0.]), dict(v=[0., 0., 1.])]
        elif k == 3: b = [cup(c, 2., 1.6, U(.05, .2), U(0, 6)), disc((c[0]+2.6, c[1]), .5, 1)]; p = [dict(v=[.8, 0., .3]), dict(v=[-.6, 0., 0.])]
        else: b = [disc((4.2, .9), .5), box((4.6, 2.3), 1.4, .6, .2, 1)]; p = [dict(free=dict(mass=2., inertia=.3, load=[0., -8., 0.])), dict(free=dict(mass=2., inertia=.4, load=[0., -8., 0.]))]; tr = .3; rho = 10.
    s = scene('%s-%d' % (kind, j), kind, w, b, p, rho, pr, tr); s = turned(s, U(0, 6)) if (j//(3 if kind in ('films', 'thin') else 2)) % 2 else s; s['off'] = U(0, 1, 2).tolist(); return s
