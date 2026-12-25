"""a wall e cells under a lattice line, slope s: the subspace cycle (vertex stars in the rows, one coarse lattice) on the energy of (u, y) with B u = G y.
python lay.py N form gam"""
import f2l as f2, rep, ev as events, numpy as np, sys, scipy.linalg as la
MASS = 0.0
def wallbody(line, e, s):
    y = lambda x: line - e + s * (x - .5); return np.array([[-.3, -.5], [1.3, -.5], [1.3, y(1.3)], [-.3, y(-.3)]])
def system(b, N, form, gam, pt=None):
    S = f2.assemble(b, N=N, form=form, gam=gam, moving=(), pairtie=pt, M=MASS); K = (S.K + MASS * S.Mm).toarray(); d = K.diagonal(); live = np.nonzero(d > 1e-200)[0]; sc = 1 / np.sqrt(d[live])
    K = K[np.ix_(live, live)] * np.outer(sc, sc); B = S.B.toarray()[:, live] * sc; Gc = []; yf = []
    for f, idx, C in S.ties:
        w, V = la.eigh(C / np.sqrt(np.outer(C.diagonal(), C.diagonal()) + 1e-300)); r = np.sqrt(C.diagonal())
        for k in range(6):
            if w[k] > 1e-10: g = np.zeros(S.npr); np.add.at(g, idx, r * V[:, k] * np.sqrt(w[k])); Gc.append(g); yf.append(f[6])
    for a, c, k in S.big: g = np.zeros(S.npr); g[a] = np.sqrt(k); g[c] = -np.sqrt(k); Gc.append(g); yf.append(('cell',) + S.bits[a][0])
    ny = len(Gc); nu = len(live); A = np.zeros((nu + ny,) * 2); A[:nu, :nu] = K; A[nu:, nu:] = np.eye(ny)
    R = np.hstack([B, -np.array(Gc).T]) if ny else B; n = np.sqrt((R ** 2).sum(1)); R = R[n > 0] / n[n > 0, None]
    return S, A, R, live, sc, yf
def null(R, tol=1e-9):
    if R.shape[0] == 0: return np.eye(R.shape[1])
    n = np.sqrt((R ** 2).sum(1)); R = R[n > 1e-14] ; n = n[n > 1e-14]
    if len(R) == 0: return np.eye(R.shape[1])
    U, s, Vt = la.svd(R / n[:, None]); return Vt[int((s > tol * s[0]).sum()):].T
def cycle(b, N, form, gam, coarse_y=False, pt=None, seed=0):
    S, A, R, live, sc, yf = system(b, N, form, gam, pt); nn = S.nn; nu = len(live); pos = np.vstack([S.nodepos, S.nodepos])[live].astype(int); comp = live // nn
    Z = null(R); Ah = Z.T @ A @ Z; Ah = (Ah + Ah.T) / 2; Lc = la.cholesky(Ah + 1e-15 * np.eye(len(Ah)), lower=True)
    fx = np.array([f[1:] if f[0] == 0 else (-9, -9) for f in yf]).reshape(-1, 2); fy = np.array([f[1:] if f[0] == 1 else (-9, -9) for f in yf]).reshape(-1, 2); fc = np.array([f[1:] if f[0] == 'cell' else (-9, -9) for f in yf]).reshape(-1, 2)
    subs = []
    def add(cols, P=None):
        if P is None: V = null(R[:, cols]); 
        else: V = P @ null(R @ P)
        if V.shape[1] == 0: return
        c = Z[cols].T @ V if P is None else Z.T @ V; q = la.qr(Lc.T @ c, mode='economic', pivoting=True); r = np.abs(q[1].diagonal()); k = int((r > 1e-9 * r[0]).sum()); subs.append(q[0][:, :k])   # orthonormal in the energy
    for i in range(N + 1):
        for j in range(N + 1):
            c = np.nonzero((abs(pos[:, 0] - 2 * i) < 2) & (abs(pos[:, 1] - 2 * j) < 2))[0]
            y = np.nonzero(((fx[:, 0] == i) & ((fx[:, 1] == j) | (fx[:, 1] == j - 1))) | ((fy[:, 1] == j) & ((fy[:, 0] == i) | (fy[:, 0] == i - 1))) | (((fc[:, 0] == i) | (fc[:, 0] == i - 1)) & ((fc[:, 1] == j) | (fc[:, 1] == j - 1))))[0] if len(yf) else np.zeros(0, int)
            if len(c): add(np.r_[c, nu + y])
    # coarse lattice of 2 h: coarse functions, and everything strictly inside a coarse cell
    m = 2 * N + 1; I1 = np.zeros((m, N + 1))
    for k in range(m):
        c = min(k // 4, N // 2 - 1); t = (k - 4 * c) / 4; I1[k, 2 * c:2 * c + 3] = (1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)
    T1 = np.eye(m)
    for k in range(0, m - 1, 2): T1[k + 1, k] -= .25          # nodal -> the basis used here (in y)
    Iy = T1 @ I1; idx = pos[:, 0], pos[:, 1]; cols = []
    for q in range(2):
        for a in range(N + 1):
            for d in range(N + 1):
                v = np.where(comp == q, I1[idx[0], a] * Iy[idx[1], d], 0) / sc
                n = np.sqrt((v * v).sum())
                if n > 0: cols.append(np.r_[v / n, np.zeros(len(yf))])
    ins = [k for k in range(nu) if pos[k, 0] % 4 and pos[k, 1] % 4]
    ins += [nu + k for k, f in enumerate(yf) if f[0] == 'cell' or coarse_y or f[1 + f[0]] % 2]
    E = np.zeros((nu + len(yf), len(ins))); E[ins, range(len(ins))] = 1; P = np.hstack([np.array(cols).T, E]); star = len(subs); add(None, P)
    n = len(Ah); M = sum(q @ q.T for q in subs); ev = la.eigvalsh(M); Ms = M - subs[-1] @ subs[-1].T; ev1 = la.eigvalsh(Ms)
    order = list(range(star)) + [star] + list(range(star))[::-1]
    def pre(r):
        x = np.zeros_like(r)
        for i in order: q = subs[i]; x += q @ (q.T @ (r - x))
        return x
    r = np.random.default_rng(seed).standard_normal(n); r /= la.norm(r); x = 0 * r; z = pre(r); p = z; rz = r @ z; it = 0; x0 = r.copy()
    while la.norm(x0 - x) > 1e-8 and it < 400: a = rz / (p @ p); x = x + a * p; r = r - a * p; z = pre(r); n_ = r @ z; p = z + n_ / rz * p; rz = n_; it += 1
    return ev, ev1, it, n
def infsup(b, N, form, gam, pt=None):
    S, A, R, live, sc, yf = system(b, N, form, gam, pt); nu = len(live); B = S.B.toarray()[:, live] * sc; X = B @ la.pinvh(A[:nu, :nu], rtol=1e-13) @ B.T + S.C.toarray(); d = 1 / np.sqrt(X.diagonal()); w = la.eigvalsh(X * np.outer(d, d)); return np.sqrt(np.maximum(w[1:5], 0))
if __name__ == '__main__':
    N, form, gam = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]); cy = 'cy' in sys.argv; h = 1 / N; line = h * (N // 4 if 'odd' not in sys.argv else N // 4 + 1)
    if N // 4 % 2 and 'odd' not in sys.argv: line = h * (N // 4 + 1)
    es = [(e, s) for s in (0,) for e in (.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9)] + [(e, s) for s in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2) for e in (s * N * .501, s * N * .2, 1e-6)]
    for a in sys.argv:
        if a.startswith('M='): MASS = float(a[2:]); es = [(.5, 0), (1e-1, 0), (1e-2, 0), (1e-4, 0), (1e-6, 0), (4e-4 * N, 1e-3)] if 'scan' not in sys.argv else [(e, 0) for e in (.3, .1, .03, .01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6)]; print('MASS', MASS)
    if 'event' in sys.argv:
        for kind in ('capbox', 'capdisc', 'plate'):
            for sd in range(3):
                mv = events.cap(np.random.default_rng(sd), N, kind)
                for d in (-1e-1, -1e-3, -1e-5, 1e-5, 1e-3, 1e-1, .5):
                    try: r, r1, it, n = cycle(mv(d), N, form, gam, cy, rep.R3 if form == 'F' else None); print('E', N, form, gam, kind, sd, 'd %.0e' % d, 'least %.1e %.1e' % (r[0], r[1]), 'steps', it, flush=True)
                    except Exception as x: print('E', N, form, gam, kind, sd, d, 'FAILED', repr(x)[:80], flush=True)
        sys.exit()
    if 'block' in sys.argv:
        for e in (.5, 1e-1, 1e-2, 1e-3, 1e-4):
            for a in (0, 1e-3):
                b = [f2.box((.5, .5), .25 - e * h, .25 - e * h, a * (e > 2e-3))]; ev, ev1, it, n = cycle(b, N, form, gam, cy); print('L', N, form, gam, 'cy' if cy else '-', 'block', 'e %.0e a %.0e' % (e, a * (e > 2e-3)), 'least+coarse', ' '.join('%.1e' % v for v in ev[:5]), 'under.05: %d' % (ev < .05).sum(), 'stars only under.05: %d least %.1e' % ((ev1 < .05).sum(), ev1[0]), 'steps', it, 'pressure', ' '.join('%.1e' % v for v in infsup(b, N, form, gam)), flush=True)
        sys.exit()
    for e, s in es:
        try: ev, ev1, it, n = cycle([wallbody(line, e * h, s)], N, form, gam, cy); print('L', N, form, gam, 'cy' if cy else '-', 'odd' if 'odd' in sys.argv else 'even', 'e %.0e s %.0e' % (e, s), 'least+coarse', ' '.join('%.1e' % v for v in ev[:5]), 'max %.1f' % ev[-1], 'under.05: %d' % (ev < .05).sum(), 'stars only under.05: %d least %.1e' % ((ev1 < .05).sum(), ev1[0]), 'steps', it, 'dim', n, 'pressure', ' '.join('%.1e' % v for v in infsup([wallbody(line, e * h, s)], N, form, gam)), flush=True)
        except Exception as x: print('L', N, form, gam, e, s, 'FAILED', repr(x)[:100], flush=True)
