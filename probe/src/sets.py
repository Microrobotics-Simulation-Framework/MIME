"""job lists"""
import numpy as np
A0 = (.21, .37, 0.); T5 = (.058086, .341849, .5)
J = lambda tag, kind, par, pose, do='ab', **k: dict(tag=tag, kind=kind, par=par, pose=[float(v) for v in pose], do=do, **k)
W = lambda g0, eps, m: dict(A=eps * g0, m=m, gap=g0 - eps * g0)
def cut(): return [J('cut', 'flat', dict(gap=1e-3), A0, 'as'), J('cut', 'flat', dict(gap=1e-3), T5, 'as'), J('cut', 'wave', W(1e-3, .3, 64), A0, 'as'), J('cut', 'wave', W(1e-3, .3, 64), T5, 'as'), J('cut', 'wave', W(1e-3, .3, 32), A0, 'as'), J('cut', 'wave', W(1e-3, .3, 64), A0, 'as', kw=dict(rho=12.8))]
def one(): return [J('one', 'cyl', dict(R=6., gap=.01), T5, 'ab', ref=[.5])]
def lowres():
    """how the lower side closes with its own lattice; same poses"""
    c = [('cyl', dict(R=6., gap=.1), T5), ('cyl', dict(R=6., gap=1e-3), T5), ('flat', dict(gap=1e-3), T5), ('wave', W(1e-3, .3, 64), T5)]; return [J('low', k, p, q, 'ab', optL=dict(scale=s)) for k, p, q in c for s in (1., .5, .25)]
SETS = dict(cut=cut, one=one, lowres=lowres)
LEAF = {.1: 2.**-3, .01: 2.**-5, 1e-3: 2.**-7, 1e-4: 2.**-8}
def design():
    r = np.random.default_rng(20261225); P = lambda: (r.random(), r.random(), r.random() * np.pi / 2); c = lambda g: dict(R=6., gap=g); o = []
    o += [J('plain', 'cyl', c(.1), P(), 'ab', ref=[.5]), J('plain', 'cyl', c(1e-3), P(), 'ab', ref=[.5]), J('plain', 'flat', dict(gap=3e-3), P(), 'ab', ref=[.5])]
    o += [J('wave', 'wave', W(1e-3, .3, 64), A0, 'abs'), J('wave', 'wave', W(1e-3, .3, 64), T5, 'abs'), J('wave', 'wave', W(1e-3, .3, 32), A0, 'abs'), J('wave', 'wave', W(4e-3, .25, 40), P(), 'ab', ref=[.5]), J('wave', 'wave', W(3e-4, .15, 128), P(), 'ab'), J('wave', 'wave', W(1e-2, .5, 16), P(), 'ab', ref=[.5])]
    o += [J('under', 'cyl', c(1e-3), (.21, -1e-3 * LEAF[1e-3], 0.), 'ab', ref=[1.]), J('under', 'cyl', c(1e-2), (.21, -.1 * LEAF[.01], 0.), 'ab', ref=[1.]), J('under', 'cyl', c(1e-4), (.21, -.1 * LEAF[1e-4], 0.), 'ab', ref=[1.])]
    o += [J('sliver', 'cyl', c(1e-2), (.21, 1e-6 * LEAF[.01], 0.), 'ab', ref=[.5])]
    o += [J('corner', 'rect', dict(a=3., b=2., th=.4, gap=.05), P(), 'ab', ref=[.5]), J('corner', 'rect', dict(a=3., b=2., th=0., gap=.02), P(), 'ab', ref=[.5])]
    o += [J('two', 'two', dict(R=3., gap=.02, R2=2., gap2=.005, th=.9), P(), 'ab', ref=[.5]), J('two', 'two', dict(R=2., gap=1., R2=2., gap2=1e-3, th=.2), P(), 'ab', ref=[.5])]
    o += [J('capped', 'cyl', c(1e-4), P(), 'ab', kw=dict(K_max=5), ref=[1.])]
    o += [J('free', 'cyl', dict(R=3., gap=6.), P(), 'ab', ref=[.5]), J('free', 'ell', dict(a=4., b=1.5, th=.5, gap=4.), P(), 'ab', ref=[.5])][:1 + 1]
    return o
SETS['design'] = design
