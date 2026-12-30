"""example8.py: the smallest thing that runs under score8.py. NOT a form: one plain cubic spline grid for the potential, rigid = stiffness 1e6, points that ignore the outlines. It is wrong by tens of %; it shows the interface only."""
import time, numpy as np, scipy.sparse as sp, scipy.linalg as la
from scipy.interpolate import BSpline
def splines(L, h, x):                              # cubic B-splines on (0, L), 0 with slope 0 at both ends; values and two derivatives at x
    n = round(L/h); k = np.r_[[0.]*3, np.linspace(0, L, n+1), [L]*3]; B = BSpline(k, np.eye(n+3), 3); return [B(x, d)[:, 2:-2] for d in (0, 1, 2)]
def solve(S, cell=1., own=1., lift=1., **k):
    t0 = time.time(); h = .5*cell; g, w = np.polynomial.legendre.leggauss(3); m = [round(L/h)*3 for L in S.room]; X, W = [], []
    for L, n in zip(S.room, m): d = L/n; X.append((np.arange(n)[:, None]*d+d*(g+1)/2).ravel()); W.append(np.tile(w*d/2, n))
    x = np.stack(np.meshgrid(*X, indexing='ij'), 2).reshape(-1, 2); w = np.outer(*W).ravel(); lab = S.where(x); A, B = [splines(L, h, z) for L, z in zip(S.room, X)]; row = lambda i, j: np.kron(A[i], B[j])           # potential p: speed = (p_y, -p_x)
    x_, y_, xx, xy, yy = row(1, 0), row(0, 1), row(2, 0), row(1, 1), row(0, 2); mu = np.minimum(S.mu(lab), 1e6); rho = S.rho(lab); a = np.sqrt(w*mu)[:, None]; b = np.sqrt(w*rho)[:, None]; R = [2*a*xy, a*(yy-xx), b*x_, b*y_]
    for l in S.laws:                               # any law: rows on (u, v, u_x, u_y, v_x, v_y); laws on a face need points on the outline
        if l.on == 'body': q = lab == l.body; r = l.rows(x[q])*np.sqrt(w[q])[:, None]; R.append(sum(r[:, i, None]*z[q] for i, z in enumerate((y_, -x_, xy, yy, -xx, -xy))))
    F = np.stack([y_.T@(w*f[:, 0])-x_.T@(w*f[:, 1]) for f in (S.force(j, x, lab) for j in range(len(S.names)))], 1); K = sum(r.T@r for r in R); t1 = time.time(); d = 1/np.sqrt(np.diag(K)); C = la.cho_factor(K*d*d[:, None]+1e-12*lift*np.eye(len(K))); c = d[:, None]*la.cho_solve(C, d[:, None]*F)
    def at(z): a, b = [splines(L, h, q) for L, q in zip(S.room, z.T)]; r = lambda i, j: np.einsum('pi,pj->pij', a[i], b[j]).reshape(len(z), -1); return np.stack([r(0, 1)@c, -r(1, 0)@c], 1)
    return dict(P=F.T@c, n=len(K), pts=len(x), steps=None, stored=len(K), t_setup=t1-t0, t_solve=time.time()-t1, warn=[], at=at)
