"""python rich.py SCENE [n= h= hb= steps=8]: the other way round. The answer at size h with body lines hb*h (every second line of the finer matrix struck out), then the same work after k steps toward the
finer functions (h/2): each step one solve with the coarse factor and one product with the finer matrix. The gain can never be more than the true error (a larger space, never beyond the true work)."""
import sys, os, json, time, resource, numpy as np, scipy.sparse as sp, lay, scene3 as sc, strike
a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; name = sys.argv[1]; h, hb, n, K = ev('h', 1.) / 2, ev('hb', .5), ev('n', 5), ev('steps', 8); t0 = time.time()
if '-' in name:
    import fscene; S = sc.get(name); m = lay.Model(S, h, hb * h, 'auto', 2 * h, 1e6, (1,), 0., wall=False)
else:
    import more; more.H0[0] = 2 * h; S = more.scene(name); hole = S['bodies'][0].get('ring') or S['bodies'][0].get('helix'); m = more.Model(S, h, hb * h, 'auto', ev('w', .5 if hole else 2 * h), 1e6, (1,), wall=False, inner=False, mirror='helix' not in S['bodies'][0])
m.fade = .25; m.build(n, n); m.boxes = m.ei = m.L = None; t1 = time.time(); s = strike.Strike(m); full = 'full' in a
if full: m.solve(); Cf = m.C
del m.val, m.idx; t2 = time.time()
import pypardiso
P, tw, sg, dead = s.map(strike.KINDS['all']); i = np.arange(len(tw)); own = tw == i; G = [0.] * (K + 1); N = [0, 0]; E = []; T = dict(coarse=0., steps=0.)
def orth(V, W, KW, A):                             # W made K-orthonormal to V and itself
    for _ in range(2):
        for v, kv in V: c = kv.T @ W; W = W - v @ c; KW = KW - kv @ c
        g = W.T @ KW; d = np.sqrt(np.maximum(np.diag(g), 1e-300)); e, U = np.linalg.eigh(g / d / d[:, None]); k = e > 1e-10 * e.max(); U = (U[:, k] / np.sqrt(e[k])) / d[:, None]; W, KW = W @ U, KW @ U
    return W, KW
for p, U_, b, rep in zip((1, -1) if m.mir else (0,), s.K, s.b, s.rep):
    if not np.abs(b).max() > 0: continue            # this half carries no load
    t = time.time(); l = np.flatnonzero(~dead & (i <= tw) & (~own | (sg == p) | (p == 0))); X = P[:, l]
    if p: X = X + P[:, tw[l]] @ sp.diags(np.where(own[l], 0., p * sg[l]))
    X = sp.csr_matrix(X)[rep]; X = X[:, np.flatnonzero(np.asarray(np.abs(X).sum(0)).ravel() > 1e-12)]; X.data[np.abs(X.data) < 1e-13] = 0; X.eliminate_zeros(); dg = U_.diagonal(); L_ = U_.T.tocsr(); mul = lambda v: U_ @ v + L_ @ v - (1 - 1e-10) * dg[:, None] * v      # the form's own shift, 1e-10 of the diagonal, in the finer matrix too
    Y = U_ @ X; H = X.T @ Y; H = sp.triu(H + H.T - X.T @ (sp.diags((1 - 1e-10) * dg) @ X), format='csr'); g = H.diagonal(); g = np.flatnonzero(g > 1e-20 * g.max()); H = H[g][:, g]; X = X[:, g]; dh = 1 / np.sqrt(H.diagonal()); H = sp.csr_matrix(sp.diags(dh) @ H @ sp.diags(dh)); H = sp.csr_matrix(H + 1e-15 * sp.identity(len(g))); H.sort_indices(); XT = X.T.tocsr()
    ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 2); ps.set_iparm(24, 0); ps.factorize(H); cs = lambda r: X @ (dh[:, None] * ps.solve(H, dh[:, None] * (XT @ r)).reshape(len(g), -1)); N[0] += len(g); N[1] += len(dg)
    on = np.flatnonzero(np.abs(b).max(0) > 1e-14 * np.abs(b).max()); bb = b[:, on]; Z = cs(bb)
    for _ in range(4): Z = Z + cs(bb - mul(Z))
    T['coarse'] += time.time() - t; t = time.time(); V = [orth([], Z, mul(Z), None)]; D = np.where(dg > 1e-20 * dg.max(), 1 / np.where(dg > 0, dg, 1), 0); c = V[0][0].T @ b; C = c.T @ c; R = bb - V[0][1] @ (V[0][0].T @ bb); G[0] = G[0] + C
    for k in range(1, K + 1):
        W = D[:, None] * R + cs(R); V.append(orth(V, W, mul(W), None)); v, kv = V[-1]; c = np.zeros((v.shape[1], b.shape[1])); c[:, on] = v.T @ R; C = C + c.T @ c; R = R - kv @ (v.T @ R); G[k] = G[k] + C; E.append([k, float(np.abs(R).max()), float(np.abs(v.T @ mul(v) - np.eye(v.shape[1])).max()), float(max(np.abs(q[0].T @ kv).max() for q in V[:-1]))])
    T['steps'] += time.time() - t; ps.free_memory(everything=True)
out = {'C%d' % k: v for k, v in enumerate(G)}; tag = '%s_h%g_hb%g' % (name, 2 * h, hb); row = dict(tag=tag, check=E, scene=name, h=2 * h, hb=hb, n=n, N=N, setup=round(t1 - t0, 1), full=round(t2 - t1, 1) if full else None, **{k: round(v, 1) for k, v in T.items()})
if full: out['Cf'] = Cf; G.append(Cf)
row['mix'] = [round(-float(strike.mixed(G[0], g)[0]), 2) for g in G[1:]]; row['one'] = [round(100 * float((1 - np.diag(G[0]) / np.diag(g)).max()), 2) for g in G[1:]]; row['mem'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
os.makedirs('out', exist_ok=True); np.savez_compressed('out/rich2_%s.npz' % tag, row=json.dumps(row), names=list(S['loads']), **out); print(json.dumps(row), flush=True)
