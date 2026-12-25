"""Is the fluid's operator on the body continuous when the face crosses the lattice? 20 events 'face node passes a lattice line' and 20 'face edge passes a lattice corner'; difference of the 3 x 3 rigid block across the event at shrinking distance.
python cross.py OUT.json 0 1 H rows"""
import sys, json, numpy as np, reg, one2, solid as So
def op(c, X, b, ears, ns, h=1., box=(14, 13), dt=.04, mu=.05):
    if ROWS == 0: return norow(c, X, b, ears, ns, h, box, dt, mu)
    m = reg.Mesh(X[b] + c, h, *box); f = one2.Fluid(m, 1., mu).setup(dt); r = X[b]; R = np.zeros((2 * len(b), 3)); R[0::2, 0] = 1; R[1::2, 1] = 1; R[0::2, 2] = -r[:, 1]; R[1::2, 2] = r[:, 0]; f.lu.free(); return R.T @ f.F @ R / dt, 0
ROWS = 1
def norow(c, X, b, ears, ns, h, box, dt, mu):
    """the same without volume rows: what is left is the triangles' own effect"""
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    m = reg.Mesh(X[b] + c, h, *box); f = one2.Fluid(m, 1., mu); A = f.Aof(dt); Aa = A[f.ia][:, f.ia]; AL = A[f.ia][:, f.il].toarray(); d = 1 / np.sqrt(Aa.diagonal()); S = sp.diags(d); Z = spl.splu((S @ Aa @ S).tocsc()).solve(d[:, None] * AL); F = A[f.il][:, f.il].toarray() - (d[:, None] * AL).T @ Z
    r = X[b]; R = np.zeros((2 * len(b), 3)); R[0::2, 0] = 1; R[1::2, 1] = 1; R[0::2, 2] = -r[:, 1]; R[1::2, 2] = r[:, 0]; return R.T @ F @ R / dt, 0
def events(c, d, X, b, tmax, hs):
    Z = X[b]; A, B = [], []; n = len(Z)
    for z in Z + c:
        for ax in (0, 1):
            for i in range(int(np.ceil(z[ax] / hs)), int(np.floor((z[ax] + d[ax] * tmax) / hs)) + 1): A.append((i * hs - z[ax]) / d[ax])
    for k in range(n):
        p, q = Z[k] + c, Z[(k + 1) % n] + c; e = q - p; nr = np.array([e[1], -e[0]]); s = nr @ d
        for i in range(1, int(14 / hs)):
            for j in range(1, int(13 / hs)):
                y = np.array([i, j]) * hs; t = (y - p) @ nr / s; u = (y - d * t - p) @ e / (e @ e)
                if 0 < t < tmax and 0 < u < 1: B.append(t)
    return np.sort(A), np.sort(B)
if __name__ == '__main__':
    ears, ns, H = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); ROWS = int(sys.argv[5]); X, T, b = So.disc(3., H); c, d = np.array([5.7131, 5.9172]), np.array([1., .37]); tm = 1.2; A, B = events(c, d, X, b, tm, 1. / ns); r = np.random.default_rng(5); out = []
    for name, E in (('node-line', A), ('edge-corner', B)):
        for t in r.choice(E, min(20, len(E)), False):
            J = []; fall = 0
            for q in (1e-3, 1e-5, 1e-7, 1e-9):
                F1, a = op(c + d * (t - q), X, b, ears, ns); F2, e = op(c + d * (t + q), X, b, ears, ns); J.append(float(np.abs(F2 - F1).max() / np.abs(F1).max())); fall = max(fall, a, e)
            out.append(dict(kind=name, t=float(t), jump=J, fall=fall, rows=ROWS, F=F1.diagonal().tolist()))
        z = np.array([o['jump'] for o in out if o['kind'] == name]); print('rows', ROWS, 'H', H, name, len(z), 'events; relative change at 1e-3 1e-5 1e-7 1e-9: median', np.median(z, 0), 'largest', z.max(0), 'over 1e-6 at 1e-9:', int((z[:, -1] > 1e-6).sum()), flush=True)
    # smooth path for scale
    P = [op(c + d * t, X, b, ears, ns)[0].diagonal().tolist() for t in np.linspace(0, tm, 25)]; P = np.array(P); print('spread of the drag over 25 places', P.std(0) / P.mean(0)); json.dump(dict(ev=out, path=P.tolist()), open(sys.argv[1], 'w'))
