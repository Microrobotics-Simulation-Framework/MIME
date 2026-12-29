"""How much energy can a flow of the form hold that the solve's points do not count?  mu = max (v, Kr v) / (v, (K + lift) v), Kr = the same energy on a careful set of points.
A flow without speed anywhere (gradient) has nought in both and does not count."""
import copy, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, pypardiso, os
def table(m, pts, data):                           # sums in the numbers of the whole list (N0), upper half, one side of the mirror
    q = copy.copy(m); q.build(pts, data); k, sg = q.new[0]; own = np.flatnonzero((k >= 0) & (np.arange(q.N0) <= q.tw)); own = own[np.argsort(k[own])]; assert (k[own] == np.arange(q.N)).all(); return sp.csr_matrix((q.val, q.idx.astype(np.int64), q.ip), (q.N, q.N)), own, k, sg, q.b[:, 0].copy()
def full(U): d = U.diagonal(); return (U + U.T - sp.diags(d)).tocsr()
class Fac:
    def __init__(s, U, lift):                      # U scaled to unit diagonal
        s.ps = ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 3 if int(os.environ.get('MKL_NUM_THREADS', '1')) > 1 else 2); ps.set_iparm(24, 0); M = U.copy().tocsr(); M = sp.csr_matrix((M.data, M.indices.astype(np.int32), M.indptr.astype(np.int32)), M.shape); M.data = M.data.copy(); M.data[M.indptr[:-1]] += lift; s.M = M; ps.factorize(M)
    def __call__(s, b): return s.ps.solve(s.M, np.asarray(b, float).reshape(len(b), -1)).reshape(np.shape(b))
    def close(s): s.ps.free_memory(everything=True)
def compare(m, pts, data, ref, dref, lifts=(1e-10,), k=8, say=print, noise=False):
    """returns per lift: the k greatest ratios, the worst flow's numbers (N0)"""
    t = time.time(); U, own, kk, sg, b = table(m, pts, data); R, ow2, *_ = table(m, ref, dref); d = U.diagonal(); tiny = d < 1e-22 * d.max(); pos = np.full(m.N0, -1); pos[ow2] = np.arange(len(ow2)); p = pos[own]; miss = p < 0; lost = np.setdiff1d(ow2, own); R = full(R); dr = R.diagonal(); print('   functions', len(own), 'in the careful sum', len(ow2), 'only there', len(lost), 'only here', int(miss.sum()), 'dropped as tiny', int(tiny.sum()), flush=True)
    use = np.flatnonzero(~tiny & ~miss); one = 1 / np.sqrt(d[use]); U = U[use][:, use]; U = (sp.diags(one) @ U @ sp.diags(one)).tocsr(); U.sort_indices(); R = R[p[use]][:, p[use]]; R = (sp.diags(one) @ R @ sp.diags(one)).tocsr(); single = R.diagonal(); F = full(U); o = []
    for lift in lifts:
        f = Fac(U, lift); n = len(use); r = np.random.default_rng(1); Q = [];  # Lanczos in the lifted energy
        op = sl.LinearOperator((n, n), lambda v: f(R @ v.ravel()), dtype=float); M = sl.LinearOperator((n, n), lambda v: F @ v.ravel() + lift * v.ravel(), dtype=float)
        x = r.standard_normal(n); V = []; al = []; be = []; v = f(R @ x); w = M.matvec(v); nr = np.sqrt(v @ w); v, w = v / nr, w / nr; P = [v]; W = [w]
        if noise:                                  # what rounding alone does to the answer: noise of 1e-16 of the terms of K x on the right side, no lift removed
            c = m.c[own[use], 0] / one; h_ = 1.1e-16 * (abs(F) @ np.abs(c)) * r.choice([-1., 1.], n); dc = f(h_); tru = float(c @ (R @ c)); o_noise = dict(noise=float(np.sqrt(max(dc @ (R @ dc), 0) / tru)), noise_counted=float(np.sqrt(max(dc @ (F @ dc), 0) / tru)), flow_careful_over_counted=tru / float(c @ (F @ c))); say('   ', {a_: '%.3g' % b_ for a_, b_ in o_noise.items()}, flush=True)
        else: o_noise = {}
        for j in range(60):                        # full re-orthogonalised
            z = f(R @ P[-1]); y = R @ P[-1]
            for _ in range(2):
                c = np.array([z @ q for q in W]); z = z - np.array(P).T @ c
                if _ == 0: al.append(c)
            wz = M.matvec(z); nr = np.sqrt(max(z @ wz, 0)); be.append(nr)
            if nr < 1e-12 * max(1, abs(al[0][0])): break
            P.append(z / nr); W.append(wz / nr)
        J = len(al); Pm = np.array(P[:J]).T; T = Pm.T @ (R @ Pm); ev, E = np.linalg.eigh((T + T.T) / 2); y = Pm @ E[:, -1]; vec = np.zeros(m.N0); q = own[use]; vec[q] = one * y; tw = m.tw[q]; g = np.flatnonzero((kk >= 0) & (sg != 0)); full_ = np.zeros(len(own)); full_[use] = one * y; vec = np.zeros(m.N0); vec[g] = sg[g] * full_[kk[g]]; f.close()
        o.append(dict(lift=lift, mu=ev[::-1][:k].tolist(), seen=float(y @ (F @ y)), careful=float(y @ (R @ y)), single=float(single.max()), vec=vec, **o_noise)); say('   lift %.0e  mu' % lift, ['%.3g' % v for v in ev[::-1][:k]], 'counted %.3g careful %.3g' % (o[-1]['seen'], o[-1]['careful']), 'worst single function %.3g' % single.max(), 'sec %.0f' % (time.time() - t), flush=True)
    return o
def where(m, vec, pts, al):                         # where does a flow keep its energy, by careful points
    q = copy.copy(m); q.c = vec[:, None]; x = np.concatenate([p[0].reshape(-1, 3) for p in pts]); w = np.concatenate([p[1].ravel() for p in pts]); j = w > 0; x, w = x[j], w[j]; u, g = q.flow(x, True); e = w * (al * (u**2).sum(1) + .5 * ((g + g.transpose(0, 2, 1))**2).sum((1, 2))); X = np.abs(m.bd[0].inv(x)) - m.bd[0].h; i = np.argsort(-e)[:3]; c = (e[:, None] * x).sum(0) / e.sum(); fam = [(m.F[f][1], float(np.abs(vec[a:b]).max())) for f, (a, b) in enumerate(m.fam)]
    return dict(centre=c.round(3).tolist(), past=(e[:, None] * X).sum(0).__truediv__(e.sum()).round(3).tolist(), spread=np.sqrt((e[:, None] * (x - c)**2).sum(0) / e.sum()).round(3).tolist(), below=float(e[x[:, 2] < .1].sum() / e.sum()), fam=fam)
