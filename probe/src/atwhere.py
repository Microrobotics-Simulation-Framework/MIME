"""python atwhere.py FORM h scene load : where the energy of the miss (their flow minus the truth) sits; by stuff and by place"""
import sys, importlib, numpy as np, atfem as af, atscene
form = importlib.import_module(sys.argv[1]); h = float(sys.argv[2]); n = sys.argv[3]; c = int(sys.argv[4]); sc, fine = atscene.get(n); f = af.Fem(sc, .7, fine, corner=.005).solve(); o = form.solve(sc, h=h, off=(.37, .21)); X = f.xq.reshape(-1, 2); e = (.003*np.sqrt(f.A)[:, None]*np.ones(f.w.shape[1])).ravel()
def strain(fl): g = lambda d: fl(X+d*e[:, None])[c]; dx = (g(np.array([1., 0]))-g(np.array([-1., 0])))/(2*e)[:, None]; dy = (g(np.array([0, 1.]))-g(np.array([0, -1.])))/(2*e)[:, None]; return np.stack([dx[:, 0], dy[:, 1], (dx[:, 1]+dy[:, 0])/2**.5])
mu = np.array([sc['fluid']['mu']]+[b['mat']['mu'] or 0 for b in sc['bodies']])[f.tag]; G = np.einsum('tqnd,tne->tqed', f.G, f.U[:, c].reshape(-1, 2)[f.C]).reshape(-1, 2, 2); B = np.stack([G[:, 0, 0], G[:, 1, 1], (G[:, 0, 1]+G[:, 1, 0])/2**.5]); A = strain(o.flow); w = (f.w*mu[:, None]).ravel(); E = lambda D: (2*(D**2).sum(0)*w).reshape(len(f.T), -1).sum(1); d = E(A-B); T = E(B); k = f.tag; print(n, 'load', c, 'P', o.P[c, c], 'true', f.Pm[c, c], 'energy of miss', d.sum()/T.sum(), 'by stuff', [round(d[k == i].sum()/T.sum(), 4) for i in range(k.max()+1)])
from mscene import rot
Q = rot(f.P[f.T].mean(1)-np.array([1.1, .7]), -.3); i, j = np.floor(Q[:, 0]/.15).astype(int), np.floor(Q[:, 1]/.1).astype(int); M = {}; 
for a, b, z in zip(i, j, d): M[a, b] = M.get((a, b), 0)+z
for (a, b), z in sorted(M.items(), key=lambda q: -q[1])[:14]: print('   box x %.2f y %.2f share of miss %.3f' % (a*.15, b*.1, z/d.sum()))
