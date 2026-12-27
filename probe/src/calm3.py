"""The lattice slides; wherever the SET of functions changes, the change is trapped to 1e-7 cell and the drags on both sides are compared."""
import sys, json, hashlib
from lean2 import *
kw = dict(a.split('=') for a in sys.argv[2:]); kind, g, h = kw['kind'], float(kw['g']), float(kw['h']); Q = np.diag(REF[kind, g])
def f(o, L, win):
    C = Case(kind, g, h, L, win, D=float(kw.get('D', 0)), sh=(.37 + o, .21 + .6 * o), th=float(kw.get('th', 25)), rad=float(kw.get('rad', 4)), nq=6)
    lo = [int(np.floor(q)) for q in [0]]; i = np.flatnonzero(C.ok & (C.K.diagonal() > 1e-24 * C.K.diagonal().max())); n = len(i); return n, C
def drag(C): return np.diag(C.solve()[0]) / Q
for L in map(int, kw['L'].split(',')):
    for win in map(int, kw.get('win', '0,1').split(',')):
        o = np.linspace(0, 1, int(kw.get('n', 9))); E = [f(x, L, win) for x in o]; J = []
        for a, b, A, B in zip(o[:-1], o[1:], E[:-1], E[1:]):
            if A[0] == B[0]: continue
            while b - a > 1e-7:
                m = (a + b) / 2; M = f(m, L, win)
                if M[0] != A[0]: b, B = m, M
                else: a, A = m, M
            J.append([round(a, 7), B[0] - A[0], float('%.2e' % (100 * abs(drag(A[1]) - drag(B[1])).max()))])
        r = dict(kind=kind, g=g, h=h, L=L, win=win, events=J, worst=max([j[2] for j in J] + [0])); open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
