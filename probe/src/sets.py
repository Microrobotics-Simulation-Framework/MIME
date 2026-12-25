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
