"""res.py SCENE POINT dt cell T: FADEcut's march with the residual of every solve printed (its factor() wrapped, nothing changed), and once more with my own refinement"""
import sys, json, numpy as np, scene9, two
from run9 import form
n, p = sys.argv[1:3]; dt, cell, T = map(float, sys.argv[3:6]); fine = len(sys.argv) > 6; d = json.load(open('sc/%s.json' % n)); P = np.array(d['rest']); rho = scene9.POINT[p]; b = dict(box=tuple(np.ptp(P, 0))) if len(P) == 4 else dict(R=float(np.hypot(*P[0]))); q0, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp; s = form('box' if len(P) == 4 else 'disc', cell, rho/dt, L=tuple(d['room']), rho=rho, rb=0., **b); R = []; old = two.factor
def factor(A, sym=True):
    g = old(A, sym)
    def go(v):
        x = g(v); r = v-A@x; k = np.linalg.norm(r)/np.linalg.norm(v) if np.any(v) else 0
        for _ in range(8 if fine else 0): x = x+g(r); r = v-A@x
        R.append((sym, k, np.linalg.norm(r)/max(np.linalg.norm(v), 1e-300))); return x
    return go
two.factor = factor; O = two.march(s, dt, T, lambda t: q0+ra(t)[0]*V, lambda t: ra(t)[1]*V)
for i, r in enumerate(O): print('%.3f F %s E %.4g book %.1e stage 1 residual %.0e -> %.0e, stage 2 %.0e -> %.0e born %d dropped %d' % (r['t'], np.round(r['F'][:2], 1), r['E'], r['book'], *R[2*i][1:], *R[2*i+1][1:], r['born'], r['dropped']))
