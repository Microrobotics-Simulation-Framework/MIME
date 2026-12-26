"""straight at the lattice events: every place on the path where a corner of a body meets a lattice line, or the gap is one or two cells. Change across a move of 2e-9 there, and across the same move .003 beside it (control: must be tiny). python events.py FORM SET:KIND,.. H [more]"""
import sys, json, os, numpy as np, near, scenes, fresh, iface, acc, t1, look
from scipy.optimize import brentq
fm, h = sys.argv[1], float(sys.argv[3]); form = near.FORMS[fm](); more = 'more' in sys.argv; os.makedirs('out', exist_ok=True); out = []
if more: acc.setmore(fm)
def corners(sc, P): return np.concatenate([np.array(s['rim'][0]) if s['rim'] else np.array(s['disc'][:2])+s['disc'][2]*np.array([[1, 0], [-1, 0], [0, 1], [0, -1.]]) for s in iface.placed(sc, P)])
for z in sys.argv[2].split(','):
    st, k = z.split(':')
    if st == 'h': f = scenes.MOVE[k]
    else: g_ = fresh.moved(k, h); nb = iface.nbody(g_(0)); f = lambda s, g_=g_, nb=nb: (g_(s), np.zeros((nb, 3)), fresh.OFF)
    U = lambda s: (lambda sc, P, off: ((corners(sc, P)-np.asarray(off))/h).ravel())(*f(s)); X = np.linspace(0, 1, 201); V = np.array([U(x) for x in X]); ev = []
    for j in range(V.shape[1]):
        for i in range(200):
            a, b = V[i, j], V[i+1, j]
            for n in range(int(np.ceil(min(a, b)-1e-9)), int(np.floor(max(a, b)+1e-9))+1):
                if (a-n)*(b-n) < 0: ev.append(('line', brentq(lambda s: U(s)[j]-n, X[i], X[i+1], xtol=1e-15, rtol=1e-14)))
    if st != 'h': ev += [('gap1', .3/1.5), ('gap2', 1.3/1.5)]
    ev = sorted({round(s, 12): (n, s) for n, s in ev if 1e-3 < s < .996}.values(), key=lambda e: e[1]); ev = ev if len(ev) <= 10 else [ev[i] for i in np.unique(np.linspace(0, len(ev)-1, 10).astype(int))]
    for a in (1e4, 0.):
        y = look.ask(form, k, h, a) if st != 'h' else t1.asker(form, f, h, a)
        for n, s in ev:
            r = []
            for c in (s, s+.003):
                A, B = y(c-1e-9), y(c+1e-9); r.append([float(np.abs(B[0]/A[0]-1).max()), float((np.sqrt(((B[1]-A[1])**2).sum((1, 2)))/np.sqrt((A[1]**2).sum((1, 2)))).max())])
            out.append(dict(form=fm, scene=z, h=h, a=a, more=more, kind=n, at=s, step=r[0], beside=r[1])); print(fm, z, 'h', h, 'a', a, 'more' if more else '', n, '%.6f' % s, 'step energy %.1e flow %.1e' % tuple(r[0]), 'beside %.1e %.1e' % tuple(r[1]), flush=True); json.dump(out, open('out/ev_%s_%g_%d_%s.json' % (fm, h, more, sys.argv[2].replace(':', '').replace(',', '-')), 'w'))
