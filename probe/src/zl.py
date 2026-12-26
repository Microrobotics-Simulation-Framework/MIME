"""The second code unchanged (zpot.py) plus, read out beside it, the power found in smaller spaces inside the same one (a ladder of function lists).
rest(): lad[l][j] = power of motion j in list l; path(): lad[step][l][body] = change of the step's force in list l."""
import re, numpy as np
import zpot, zpot_space as zs
LISTS = {'a16': 'A16', 'm18': 'b2 bX1 bY1 bT0 g0 gX0 gY0 w0 k0', 'c10': 'b2 bX0 bY0 g0 w0', 'c8': 'b2 g0 w0'}
def ladder(sp):
    o = []; nt = sp.nt
    for l in LISTS.values():
        k = zs.sub_terms(zs.OPT['set'], l); c_ = lambda m, w: np.concatenate([q*nt+k for q in range(m)]+[np.arange(m*nt, w)]); o.append(zs.Level(sp.cell, [(None, None, c, zs.tri(R[:, c_(len(c), R.shape[1])])) for _, _, c, R in sp.box], len(k), sp.nz))
    return o
src = open(zpot.__file__).read()
def put(a, b):
    global src
    assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, b)
put("d, v = differ(sp, L, k, Y, Field(sp, A, X[:, act], U[:, act]), U[:, act]);", "LAD.append(np.zeros((len(LISTS), m)))\n            for l, V in enumerate(ladder(sp)):\n                bb = np.zeros((V.n, m)); bb[V.nc*V.nt:] = b[A.nc*A.nt:]*A.dz[:, None]/V.dz[:, None]; y = direct(V, U[:, act], bb[:, act]); LAD[-1][l, act] = sum(((a@y[ix]+T@U[:, act])**2).sum(0) for a, T, ix in zip(V.R, V.T, V.ix))\n            d, v = differ(sp, L, k, Y, Field(sp, A, X[:, act], U[:, act]), U[:, act]);")
put("def rest(sc, h=1., off=(0., 0.), t=0., pts=None, count=True, tell=True):\n", "def rest(sc, h=1., off=(0., 0.), t=0., pts=None, count=True, tell=True):\n    global LAD; LAD = []\n")
put("    o = dict(R=R, u=u,", "    o = dict(lad=np.sum(LAD, 0), R=R, u=u,")
put("ef.append((gl - ga).reshape(nb, 3)); ", "ef.append((gl - ga).reshape(nb, 3)); lad.append([(V_.pair(direct(V_, Ub), Ub)[0][:3 * nb, 0] - ga).reshape(nb, 3) for V_ in ladder(sp)])")
put("es = 0.; ef = [];", "es = 0.; ef = []; lad = [];")
put("out['est'].append((es, et));", "out['est'].append((es, et)); out['lad'].append(np.sum(lad, 0));")
put("'est', 'Dr')", "'est', 'Dr', 'lad')")
N = {'LISTS': LISTS, 'ladder': ladder, '__name__': 'zl_', '__file__': __file__}; exec(compile(src, 'zl_src', 'exec'), N)
rest, path = N['rest'], N['path']
