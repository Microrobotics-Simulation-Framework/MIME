import numpy as np, scipy.linalg as sla, argparse, json, time, resource, gc, mg, sysb
ap = argparse.ArgumentParser()
A = ap.add_argument
A('pose', type=int)
A('lev', type=int)
A('--h', type=float, default=2.0)
A('--m', type=float, default=2.0)
A('--ecc', type=float, default=3.9)
A('--patch', default='star')
A('--kcut', type=float, default=1e-10)
A('--tol', type=float, default=1e-10)
A('--ng', type=int, default=4)
A('--w', default='box:parts:block')
A('--nq', type=int, default=8)
A('--null', default='drop')
A('--every', type=int, default=1)
A('--cut', type=float, default=1e-09)
A('--out', default='out/dense.json')
a = ap.parse_args()
mg.KCUT = a.kcut
res = dict(vars(a))
t0 = time.time()

def save(m=''):
    res['wall'] = time.time() - t0
    res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    json.dump(res, open(a.out, 'w'), indent=0)
    print(m, '%.0f s %.1f GiB' % (res['wall'], res['peak_gib']), flush=True)
Y = sysb.Sys(a.pose, a.lev, a.m, a.h, a.ecc, w=a.w, tol=a.tol, ng=a.ng, nq=a.nq, patch=a.patch, every=bool(a.every), null=a.null)
M, S, Lf = (Y.M, Y.S, Y.Lf)
Dk_ = Lf.D[:Lf.nk].tocsr()
res.update(n=Lf.n, rows=S.nrow, eps0=Y.eps0, eps=[(l.M.K, float(np.median(l.eps)), float(l.eps.max())) for l in M.lev[:-1]], levels=[(l.M.K, l.M.nc, l.n, len(l.pl), int(sum((X[1].shape[1] for X in l.E)))) for l in M.lev])
save('built')
dc = 1 / np.sqrt(Lf.kdiag)
X = np.asfortranarray(Dk_.multiply(dc[None]).toarray())
nk = X.shape[0]
Q, R, pv = sla.qr(X, overwrite_a=True, mode='economic', pivoting=True, check_finite=False)
dg = np.abs(np.diag(R))
res['energy_pivots_low'] = dg[-60:].tolist()
k = int((dg > a.cut * dg[0]).sum())
res['kept'] = k
del X
gc.collect()
save('qr')
G = Lf.B.multiply(dc[None]).tocsr()[:, pv[:k]].toarray()
G = G - np.outer(S.one, S.one @ G)
G = sla.solve_triangular(R[:k, :k], G.T, trans='T', overwrite_b=True, check_finite=False).T
del R
gc.collect()
Q = np.asfortranarray(Q[:, :k])
gc.collect()
rn = np.linalg.norm(G, axis=1)
G /= rn[:, None]
sv = np.linalg.svd(G @ G.T, compute_uv=False) ** 0.5
res['row_sv_low'] = sv[-40:].tolist()
rk = len(rn) - 1
res['dim_kernel'] = k - rk
U, s1, Vt = np.linalg.svd(G, full_matrices=False)
Vr = Vt[:rk].T
del Vt, G
gc.collect()
H, tau = sla.lapack.dgeqrf(np.asfortranarray(Vr))[:2]

def toW(Z):
    c = np.asfortranarray(Q.T @ Z)
    c = sla.lapack.dormqr('L', 'T', H, tau, c, 64 * c.shape[1])[0]
    return c[rk:]

def fromW(C):
    c = np.zeros((k, C.shape[1]), order='F')
    c[rk:] = C
    return Q @ sla.lapack.dormqr('L', 'N', H, tau, c, 64 * C.shape[1])[0]
nz = k - rk
save('kernel %d of %d' % (nz, k))
lift = [np.eye(1)]

def tofine(i, E):
    for l in M.lev[:i][::-1]:
        E = l.C @ E
    return M.outD(E)
P = np.zeros((nz, nz), order='F')
res['span'] = []
off = 0.0
for i, l in enumerate(M.lev):
    buf = []
    m = 0

    def flush():
        global P, off
        if not buf:
            return
        E = np.zeros((l.D.shape[0], sum((b[1].shape[1] for b in buf))))
        o = 0
        for rr, Es, _ in buf:
            E[rr, o:o + Es.shape[1]] = Es
            o += Es.shape[1]
        E = tofine(i, E)
        c = toW(E)
        off = max(off, float(np.abs(1 - (c ** 2).sum(0)).max()))
        P += c @ c.T
        buf.clear()
    for X in l.E:
        buf.append(X)
        m += X[1].shape[1]
        if m > 1000:
            flush()
            m = 0
    flush()
    ev = sla.eigvalsh(P, check_finite=False)
    res['span'].append(dict(level=l.M.K, functions=int(sum((X[1].shape[1] for X in l.E))), outside=off, low=ev[:60].tolist(), under=[[t, int((ev < t).sum())] for t in (1e-14, 1e-12, 1e-10, 1e-08, 1e-06, 0.0001, 0.001, 0.01, 0.1)]))
    save('span %d: %s low %s' % (l.M.K, res['span'][-1]['under'], ev[:3]))
del P
gc.collect()
for nm, c in (('all', True), ('fine_only', False)):
    T = np.zeros((nz, nz), order='F')
    for o in range(0, nz, 400):
        C = np.zeros((nz, min(400, nz - o)))
        C[np.arange(o, o + C.shape[1]), np.arange(C.shape[1])] = 1
        T[:, o:o + C.shape[1]] = toW(M.cycle(fromW(C), c, False)[1])
    res['asym_' + nm] = float(np.abs(T - T.T).max())
    ev = sla.eigvalsh((T + T.T) / 2, check_finite=False)
    res['a_' + nm] = dict(low=ev[:60].tolist(), top=ev[-3:].tolist(), under=[[t, int((ev < t).sum())] for t in (1e-10, 1e-08, 1e-06, 0.0001, 0.001, 0.01, 0.05, 0.1, 0.2, 0.5)])
    save('%s: low %s top %s %s' % (nm, ev[:6], ev[-1], res['a_' + nm]['under']))
