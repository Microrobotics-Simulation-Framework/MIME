"""Least and largest generalised eigenvalue of (B A^-1 B' + C, pressure mass) without the constants, through one crossing.
python beta.py var,var toh off mode   (mode tip: heights in one cell; lat: strip widths at height f)"""
import sys, json, os
import numpy as np, scipy.linalg as sl, scipy.sparse.linalg as spl
from geo import wall_rig
N = int(os.environ.get('N', '8')); h = 1 / N
def beta(R):
    K, B, M, Z = R.assemble()
    nf = 2 * (R.nU + R.nE)
    A = K[:nf, :nf].tolil()
    d = A.diagonal(); z = np.where(d == 0)[0]
    for i in z: A[i, i] = 1.0
    A = A.tocsc(); d = A.diagonal()
    import scipy.sparse as sp
    D = sp.diags(1 / np.sqrt(d)); A = (D @ A @ D + 1e-13 * sp.identity(nf)).tocsc()
    Bf = (B[:, :nf] @ D).toarray()
    S = Bf @ spl.splu(A).solve(Bf.T)
    Mp = np.zeros((R.nR, R.nR))
    for r in range(len(R.rects)):
        x, y, W = R.quad(r)
        P = R.psis(r, x, y); ids = [p[0] for p in P]; Q = np.array([p[1] for p in P])
        Mp[np.ix_(ids, ids)] += (Q * W) @ Q.T
    C = np.zeros_like(Mp)
    for ra, rb, c in getattr(R, 'ties', []):
        e = np.zeros(R.nR); e[ra] = 1
        if rb >= 0: e[rb] = -1
        C += min(c, 1e6) * h * h / R.mu * np.outer(e, e)
    T = np.eye(R.nR)                                   # each part's three functions made orthonormal, so slivers are measured fairly
    for p in range(len(R.parts)):
        i = R.prow[p][0][0] + np.arange(3)
        T[np.ix_(i, i)] = np.linalg.inv(np.linalg.cholesky(Mp[np.ix_(i, i)]))
    Ti = np.linalg.inv(T).T
    S, C, Mp, Z = T @ S @ T.T, T @ C @ T.T, T @ Mp @ T.T, Ti @ Z
    s = 1 / np.sqrt(np.diag(Mp)); sc = lambda X: s[:, None] * X * s[None]
    Zc = sl.null_space((Mp @ Z).T * s[None])          # orthogonal to the constants, in scaled coordinates
    f = lambda X: .5 * (Zc.T @ sc(X) @ Zc + (Zc.T @ sc(X) @ Zc).T)
    w0 = sl.eigh(f(S), f(Mp), eigvals_only=True); w = sl.eigh(f(S + C), f(Mp), eigvals_only=True)
    return np.sqrt(max(w0[0], 0)), np.sqrt(max(w[0], 0)), np.sqrt(w0[-1]), R.nR, R.nU + R.nE
toh, off, mode = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
os.makedirs('out', exist_ok=True)
fo = open('out/beta_%s_%s_%g.jsonl' % (mode, sys.argv[1].replace(',', ''), toh), 'w')
for var in sys.argv[1].split(','):
    for e in ((-0.5, -1e-3, -1e-9, 1e-9, 1e-6, 1e-3, .03, .1, .3, .6, .9, .99) if mode == 'tip' else (-4e-3, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, .1, .4)):
        R = wall_rig(N, var, toh, off if mode == 'tip' else e, (.5 + e * h) if mode == 'tip' else (.5 + off * h), n=7)
        b0, b, t, nR, nF = beta(R)
        fo.write(json.dumps(dict(mode='beta', var=var, sub=mode, e=e, b0=b0, b=b, top=t, nR=nR, nF=nF)) + '\n'); fo.flush()
        print(var, mode, '%8.1e' % e, 'beta rows alone %.4f  with compliance %.4f  top %.3f' % (b0, b, t), nR, nF, flush=True)
