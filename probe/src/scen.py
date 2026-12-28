"""scenes for both programs: rest box a x b, bent, turned, placed; loads: push x, y, turn, stretch, shear, bend"""
import math, numpy as np
from coat import Arc
def loads(mp, a, b, bend=True):
    c = mp(np.zeros(1), np.zeros(1))[0][0]; t = mp.th; e = np.array([math.cos(t), math.sin(t)]); n = np.array([-e[1], e[0]]); s = 1/(a*b); R = math.sqrt(a*b); O = np.zeros((2, 2)); E, N = np.outer(e, e), np.outer(n, n); m = lambda A: (A/R*s).tolist()
    L = [dict(f0=(s*e).tolist(), A=O.tolist()), dict(f0=(s*n).tolist(), A=O.tolist()), dict(f0=[0, 0], A=m(np.outer(n, e)-np.outer(e, n))), dict(f0=[0, 0], A=m(E-N)), dict(f0=[0, 0], A=m(np.outer(n, e)+np.outer(e, n)))]
    if bend: L.append(dict(f0=(-s*n).tolist(), A=O.tolist(), bend=[12*s/a**2, e.tolist(), n.tolist()]))
    for l in L: l.update(body=0, c=c.tolist())
    return L
def poly(mp, a, b, n):
    x = np.linspace(-a/2, a/2, n+1); y = np.linspace(-b/2, b/2, 2); X = np.r_[x, x[::-1]]; Y = np.r_[0*x-b/2, 0*x+b/2]; return mp(X, Y)[0]
def scene(mp, a, b, mu, ar=0., k=0., room=(8., 6.), n=1, L=None):
    import mscene as ms; return dict(name='x', tag='', room=[[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], open=[], fluid=ms.mat(), bodies=[dict(poly=poly(mp, a, b, n).tolist(), mat=ms.mat(mu, k=k))], loads=L or loads(mp, a, b), given=[None], drive=[], a=ar, frame=(0, [0, 0]))
