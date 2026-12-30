"""python hold.py SCENE 'dict of arms': holding force with an old flow, error by cause"""
import sys, json, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
from form import *; from scene8 import Scene; from score8 import held, compare, refer
S = Scene('scenes/%s.json' % sys.argv[1]); z, own = refer(S); jo = S.names.index('old'); true = held(S, z['P']); print('true force', true, flush=True)
def build(**o):
    lift = o.pop('lift', 1e-13); return Form([dict(poly=b.outline, mu=None if b.rigid else b.stiff, rho=b.rho, th=b.pose.th, K=b.K) for b in S.bodies], S.room, S.rho0, lift=lift, **o)
def err(P): h = held(S, P); return [round(float(v), 3) for v in 100*(np.asarray(h)-true)/np.linalg.norm(true)]
def fit(f):
    """the old flow fitted by the form's functions in motion energy, the body's speed told"""
    K = 0; b = 0; E = 0; parts = []
    for q in np.array_split(np.arange(f.npt), max(1, f.npt//8000)):
        x, w, g = f.x[q], f.wt[q]*(f.tag[q] < 0), f.tag[q]; r = f.rows(x); o = S.old(x); a = sp.diags(np.sqrt(w)); A = sp.vstack([a@r[0], a@r[1]]).tocsr(); K = K+A.T@A; b = b+A.T@np.r_[np.sqrt(w)*o[:, 0], np.sqrt(w)*o[:, 1]]; E += (w*(o**2).sum(1)).sum(); parts.append((q, o))
    K = K.toarray(); c = np.zeros(f.N); G = f.G[0]; V = np.array(S.hold['V'], float); c[G['oh']:G['oh']+3] = V; dg = np.diag(K); i = np.setdiff1d(np.flatnonzero(dg > 1e-26*dg.max()), np.arange(G['oh'], G['oh']+3)); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d*d[:, None]; L = la.cho_factor(A+1e-13*np.eye(len(i)), lower=True); y = d*(b-K@c)[i]; t = la.cho_solve(L, y)
    for _ in range(6): t += la.cho_solve(L, y-A@t)
    c[i] = d*t; bins = np.array([0, .02, .05, .1, .2, .5, 1, 2, 99]); H = np.zeros(8); T = np.zeros(8)
    for q, o in parts:
        x, w = f.x[q], f.wt[q]*(f.tag[q] < 0); r = f.rows(x); e = ((r[0]@c-o[:, 0])**2+(r[1]@c-o[:, 1])**2)*w; k = np.digitize(segd(x, G['poly']), bins)-1; H += np.bincount(k, e, 8)[:8]; T += np.bincount(k, w*(o**2).sum(1), 8)[:8]
    return c, H, T, E
for nm, o in eval(sys.argv[2]).items():
    o = dict(o); do = o.pop('fit', 0); f = build(**o); f.solve(len(S.names), S.force); print(nm, 'n', f.n, 'pts', f.npt, 'hold err % (x, y, turn)', err(f.P), 'res %.0e' % f.res, flush=True)
    if do:
        c, H, T, E = fit(f); print('   rest of the old flow, % of its motion energy', round(100*H.sum()/E, 4), 'by way 0 .02 .05 .1 .2 .5 1 2:', (100*H/E).round(4).tolist(), 'energy there', (100*T/E).round(1).tolist(), flush=True)
        def F2(j, x, g):
            if j != jo: return S.force(j, x, g)
            r = f.rows(x); return S.rho(g)[:, None]*np.stack([r[0]@c, r[1]@c], 1)
        f.solve(len(S.names), F2); print('   old flow replaced by its fit: hold err', err(f.P), flush=True)
