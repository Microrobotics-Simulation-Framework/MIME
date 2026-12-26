"""Rows near a square lattice, and their strength on ordinary seeds."""
import numpy as np
from scipy.linalg import eigh
from vor import *
np.set_printoptions(precision=2, linewidth=170)
n = 8; L = (n, n); k = 2*np.pi/n; rng = np.random.default_rng(5)
q = np.stack(np.meshgrid(np.arange(n)+.5, np.arange(n)+.5), -1).reshape(-1, 2); D1, D2 = rng.uniform(-1, 1, (2, n*n, 2))
wf = lambda x: np.c_[np.sin(k*x[:, 0])*np.cos(k*x[:, 1]), -np.cos(k*x[:, 0])*np.sin(k*x[:, 1])]
def strength(X, form):
    r = energy(form, X, L, wf); G, B, K, m = r[2:6]; N = len(G['V']); Lp = np.zeros((N, N)); c = G['A']/G['r']; i, j = G['i'], G['j']
    np.add.at(Lp, (i, i), c); np.add.at(Lp, (j, j), c); np.add.at(Lp, (i, j), -c); np.add.at(Lp, (j, i), -c)
    Z = np.linalg.svd(np.ones((1, N)))[2][1:].T
    Cd = Cs = 0*Lp
    if 'C' in G:
        c = 2*G['A']/G['r']; Cd = np.zeros((N, N)); Cs = Cd.copy()
        for M_, c_ in ((Cd, c), (Cs, G['A']*G['r']/4)): np.add.at(M_, (i, i), c_); np.add.at(M_, (j, j), c_); np.add.at(M_, (i, j), -c_); np.add.at(M_, (j, i), -c_)
    e1 = eigh(Z.T@((B/m)@B.T+Cd)@Z, Z.T@Lp@Z, eigvals_only=True)
    e2 = eigh(Z.T@(B@np.linalg.solve(K+1e-9*np.diag(m), B.T)+Cs)@Z, Z.T@np.diag(G['V'])@Z, eigvals_only=True); return e1[0], e1[-1], e2[0]
import sys
for form in sys.argv[1:] or ('F1a', 'F1b', 'F2', 'F3'):
    for a in (1e4, 1.):
        for e in (.1, .03, .01, .003):
            s = np.linspace(-3*e, 3*e, 61); E = np.array([energy(form, q+e*D1+t*D2, L, wf, a)[0] for t in s])/(max(a, 2*k*k)*n*n/4)
            print(form, 'a', a, 'passing the lattice at', e, 'E range %.3e' % np.ptp(E), 'steepest slope %.3e' % np.abs(np.diff(E)/np.diff(s)).max())
    for t in (.3, .1, .03, .01): print(form, 'jitter', t, 'rows: least, most against two-point Laplacian; least in Stokes', np.array(strength(q+t*D1, form)))
    # evenly relaxed seeds
    X = q+.3*D1
    for _ in range(30):
        G = geom(X, L, 'per'); M = np.zeros((n*n, 2)); 
        tri = G['A'][:, None]*G['di'][:, None]/2*(G['xi']+2*G['c'])/3; dj = (G['r']-G['di'])[:, None]; t2 = G['A'][:, None]*dj/2*(G['xj']+2*G['c'])/3
        np.add.at(M, G['i'], tri-G['A'][:, None]*G['di'][:, None]/2*X[G['i']]); np.add.at(M, G['j'], t2-G['A'][:, None]*dj/2*G['xj']); X = X+M/G['V'][:, None]
    X = np.mod(X, n); print(form, 'relaxed seeds', np.array(strength(X, form)))
