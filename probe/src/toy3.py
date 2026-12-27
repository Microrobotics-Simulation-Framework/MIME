"""Marches of the 3-D toy (flow = curl(S a), smooth wall factor, periodic quadratic splines): walls drift over the lattice, a load that turns in time, density/step s. Several stops and starts on the same matrices.
python toy3.py OUT key=value: n s steps cells (walls' travel in cells) wall=1,2,0 load=smooth|nearwall vars=kind:tol:start,.."""
import sys, json, time
import numpy as np, scipy.sparse as sp
import aux3, cert
a = dict(n='8', s='0', steps='16', cells='1', wall='1,2,0', load='smooth', vars='u:1e-2:0'); a.update(q.split('=', 1) for q in sys.argv[2:]); n = int(a['n']); s = float(a['s']); N = int(a['steps']); m = np.array([float(v) for v in a['wall'].split(',')]); t0 = time.time(); V = [('u', 1e-11, 0)] + [(q[0], float(q[1]), int(q[2])) for q in (v.split(':') for v in a['vars'].split(','))]; K = len(V)
h = 1 / n; gx, gw = np.polynomial.legendre.leggauss(4); T1 = (gx + 1) / 2; W = np.einsum('q,r,s->qrs', gw, gw, gw).ravel() / 8 * h ** 3; B0, B1, _ = aux3.b1d(T1); B1 = B1 / h; ten = lambda p, q, r: np.einsum('aq,br,cs->abcqrs', p, q, r).reshape(27, -1); N0 = ten(B0, B0, B0); dN = np.stack([ten(B1, B0, B0), ten(B0, B1, B0), ten(B0, B0, B1)])
T = np.stack(np.meshgrid(T1, T1, T1, indexing='ij'), -1).reshape(-1, 3); ce = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing='ij'), -1).reshape(-1, 3); al = np.stack(np.meshgrid(*(np.arange(3),) * 3, indexing='ij'), -1).reshape(-1, 3); gl = ((ce[:, None] + al[None]) % n) @ np.array([n * n, n, 1]); dof = (np.arange(3)[None, :, None] * n ** 3 + gl[:, None]).reshape(len(ce), 81); X = (ce[:, None] + T[None]) * h; nd = 3 * n ** 3


def vel(c):
    """sparse map from unknowns to velocities at all points (x square root of weight)"""
    S, g, _ = aux3.factor(X, m, c); D = g[..., None] * N0.T[None, :, None] + S[..., None, None] * dN.transpose(2, 0, 1)[None]; U = np.einsum('ijk,cqja->cqika', aux3.EPS, D).reshape(len(ce), -1, 81) * np.repeat(np.sqrt(W), 3)[None, :, None]; k = U.shape[1]
    return sp.csr_matrix((U.ravel(), (np.repeat(np.arange(len(ce) * k), 81), np.repeat(dof, k, 0).ravel())), (len(ce) * k, nd))


def force(c, t):
    f = aux3.loads(X, m, c, h); p = .5 * (1 - np.cos(2 * np.pi * t)); q = np.roll(f[a['load']], 1, -1); return ((np.cos(2 * t) * f[a['load']] + (.3 + p) * q) * np.sqrt(W)[None, :, None]).reshape(-1)


hist = []; rows = []; wo = None; rng = np.random.default_rng(2); C0 = .21 * h
for k in range(N + 1):
    t = k / max(N, 1); c = (C0 + float(a['cells']) * h * t) * np.abs(m).max(); A, _ = aux3.assemble(n, m, c); G = vel(c); f = G.T @ force(c, t); s_ = s if k else 0.
    K0 = A
    if s_: A = (A + s_ * (G.T @ G)).tocsr()
    M = aux3.Helper(A, n); app = lambda x: A @ x; cyc = lambda r: np.stack([M(r[:, i]) for i in range(r.shape[1])], 1); b = np.repeat(f[:, None], K, 1)
    if s_: b = b + s_ * (G.T @ wo)
    x = np.zeros((nd, K + 4))
    for j, v in enumerate(V):
        for w, y in zip({0: (), 1: (1.,), 2: (2., -1.), 3: (3., -3., 1.)}[min(v[2], len(hist))], hist): x[:, j] += w * y[:, j]
    d = np.sqrt(A.diagonal())
    # S(m.x) m is a gradient: the potentials with no flow at all (S p(x) for a wall across x)
    Y0 = np.repeat(m, n ** 3)[:, None] / np.sqrt(m @ m * n ** 3) if np.count_nonzero(m) > 1 else np.concatenate([np.kron(np.eye(n), np.ones((n * n, 1))), np.zeros((2 * n ** 3, n))]) / n; g4 = d[:, None] * rng.standard_normal((nd, 4)); g4 -= Y0 @ (Y0.T @ g4); R = np.hstack([b - A @ x[:, :K], g4])
    J0 = np.r_[2 * cert.dot(b, x[:, :K]) - cert.dot(x[:, :K], A @ x[:, :K]), np.ones(4)]; ask = any(v[0] == 'c' for v in V)
    Xs, _, H, low = cert.pcg(app, cyc, x, R, J0, [v[:2] for v in V] + [('n', 1 if ask else None)] * 4, most=600, probes=list(range(K, K + 4)) if ask else (), C=1., grow=True, scale=lambda x, a: cert.dot(x[:, a], K0 @ x[:, a]) + (s_ * ((G @ x[:, a] - wo[:, np.minimum(a, K - 1)]) ** 2).sum(0) if s_ else 0.)); y = Xs[:, :K]
    # own exact answers of every column: the reference column's solver on the remaining residual
    r = b - A @ y; e, _, _, _ = cert.pcg(app, cyc, np.zeros_like(r), r, np.zeros(K), [('u', 1e-7)] * K, most=600, grow=True); ex = y + e; J = cert.dot(ex, A @ ex); en = np.sqrt(np.abs(cert.dot(e, A @ e)) / J); u = G @ y; um = np.sqrt((ex[:, 0] @ (G.T @ (G @ ex[:, 0])))); D = np.sqrt(((u - u[:, :1]) ** 2).sum(0)) / um; w0 = b[:, 0] @ ex[:, 0]; P = np.abs(f @ (y - ex[:, :1])) / abs(f @ ex[:, 0])
    ro = dict(k=k, it=[H[j]['it'] for j in range(K)], est=[H[j].get('est', 0) for j in range(K)], en=en.tolist(), drift=D.tolist(), power=P.tolist(), J=J.tolist())
    if low: l_ = low.L[K]; q = l_.ritz(); ro.update(low=low.m, ritz=float(q[0]), top=float(q[-1]), itp=len(l_.al))
    rows.append(ro); hist = ([y] + hist)[:3]; wo = u; json.dump(dict(args=a, vars=V, rows=rows, sec=time.time() - t0), open(sys.argv[1], 'w'))
    if k < 2 or k % 8 == 0: print(k, ro['it'], 'low', ro.get('low'), ro.get('ritz'), 'sec %.0f' % (time.time() - t0), flush=True)
