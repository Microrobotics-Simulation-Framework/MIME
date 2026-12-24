"""The split of the saddle steps, one weight, S3C's device (dev.Gen2: surface psi + face patches). python sp.py POSE LEVELS [--do a,b,c] [--out out/x.json]
 a: MINRES, one cycle a step (S3C's count), with the TRUE residual every step: steps to its own residual 1e-8, steps to the true residual 1e-8.
 b: the rows alone: CG on the Schur complement  proj B H^-1 B' proj  with the leaf row metric, H^-1 by inner CG to 1e-12 (the device's cycle). Steps, the Lanczos
    spectrum of (row metric x Schur complement), and where its extreme Ritz vectors live (by leaf).
 c: MINRES with H^-1 by inner CG to 1e-12 (velocity block exact), the true residual every step.
True residual: |rhs - A x| / |rhs|, Euclidean, as fc.Rig.saddle; 'scaled': the velocity part divided by sqrt(diag H) (unit-norm functions)."""
import numpy as np, sys, time, json, argparse, fc, dev, poses, dg, f1, refs
from solve import cg, dot
def minres_true(A, M, b, tol=1e-8, maxit=400, scale=None, every=1, drag=None, own_stop=0.):
    """solve.minres with the true residual recorded; runs until the TRUE residual is under tol (or maxit). Returns x, hist (own), true, true scaled, drag history."""
    add = lambda a, x, c, y: [a * u + c * v for u, v in zip(x, y)]; ip = lambda x, y: sum(dot(u, v) for u, v in zip(x, y))
    nb = np.sqrt(ip(b, b)); nbs = np.sqrt(dot(b[0] * scale, b[0] * scale) + dot(b[1], b[1])) if scale is not None else 1.
    x = [np.zeros_like(u) for u in b]; v0 = [np.zeros_like(u) for u in b]; w0 = v0; w1 = v0
    v1 = b; z = M(v1); g = np.sqrt(ip(z, v1)); g0 = g; eta = g; s0 = s1 = 0.0; c0 = c1 = 1.0; gold = 1.0; hist = []; tr = []; trs = []; dr = []
    for k in range(maxit):
        z = [u / g for u in z]; Az = A(z); d = ip(Az, z)
        v2 = add(1, Az, -d / g, v1); v2 = add(1, v2, -g / gold, v0)
        z2 = M(v2); g2 = np.sqrt(max(ip(z2, v2), 0))
        a0 = c1 * d - c0 * s1 * g; a1 = np.hypot(a0, g2); a2 = s1 * d + c0 * c1 * g; a3 = s0 * g
        c2 = a0 / a1; s2 = g2 / a1
        w2 = [(p - a3 * q - a2 * t) / a1 for p, q, t in zip(z, w0, w1)]
        x = add(1, x, c2 * eta, w2); eta = -s2 * eta; hist.append(abs(eta) / g0)
        if k % every == every - 1 or hist[-1] < tol:
            q = A(x); res = [u - v for u, v in zip(b, q)]; tr.append(np.sqrt(ip(res, res)) / nb)
            trs.append(np.sqrt(dot(res[0] * scale, res[0] * scale) + dot(res[1], res[1])) / nbs if scale is not None else tr[-1]); dr.append(drag(x[0]) if drag else 0.)
            if tr[-1] < tol or not np.isfinite(tr[-1]): break
            if hist[-1] < own_stop: break                     # the own residual says done and the true one does not: the caller restarts
        else: tr.append(np.nan); trs.append(np.nan); dr.append(np.nan)
        v0, v1, z = v1, v2, z2; gold, g = g, g2; w0, w1 = w1, w2; c0, c1, s0, s1 = c1, c2, s1, s2
    return x, np.array(hist), np.array(tr), np.array(trs), np.array(dr)
def first(h, tol):
    q = np.flatnonzero(np.asarray(h) < tol); return int(q[0]) + 1 if len(q) else None
def pcg_lanczos(A, M, b, tol=1e-8, maxit=150):
    """CG; returns x, steps, residual history, the Lanczos matrix, and the bases R (residuals) and Z (preconditioned), each scaled so that Z' R = I"""
    x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = dot(r, z); nb = np.sqrt(dot(b, b)); al = []; be = []; hist = []; Rb = []; Zb = []
    for k in range(maxit):
        s = (-1)**k / np.sqrt(rz); Rb.append(s * r); Zb.append(s * z)
        q = A(p); a = rz / dot(p, q); x += a * p; r = r - a * q; al.append(a); hist.append(np.sqrt(dot(r, r)) / nb)
        if hist[-1] < tol: break
        z = M(r); rn = dot(r, z); be.append(rn / rz); p = z + (rn / rz) * p; rz = rn
    m = len(al); T = np.zeros((m, m))
    for i in range(m):
        T[i, i] = 1 / al[i] + (be[i-1] / al[i-1] if i else 0)
        if i + 1 < m: T[i, i+1] = T[i+1, i] = np.sqrt(be[i]) / al[i]
    return x, m, hist, T, np.array(Rb), np.array(Zb)
def leafinfo(S):
    lv = np.array([K for K, x in S.leaf]); hk = S.h0 / 2.**lv; rel = S.piv[:, 0] / hk**3; loc = np.array([np.array(x) - S.o[K] for K, x in S.leaf]); nK = np.array([S.n[K] for K in lv])
    edge = (lv > 0) & (np.minimum(loc.min(1), (nK[:, None] - 1 - loc).min(1)) == 0)                        # a refined leaf in the outermost layer of its own region
    nextto = np.zeros(len(lv), bool)                                                                      # a leaf of level k-1 that touches the surface of region k from outside
    for e, (K, x) in enumerate(S.leaf):
        if K < S.L:
            c = 2 * np.array(x) - S.o[K+1]; nextto[e] = bool(((c >= -2) & (c <= S.n[K+1])).all())
    return lv, rel, edge, nextto
def metric_var(S, Gn, src='gen', mode='sum'):
    """Leaf row metrics. src: 'rig' (the rig's columns) or 'gen' (the generating system: with the surface psi). mode: 'sum' (S3C's: sum over levels of B Z_k B'),
    'fine' (the leaf's own level only), 'chain' (one patch: the 27 nodes of the cell of every level that holds the leaf). Through QRs, no threshold."""
    import scipy.linalg as sla
    if src == 'gen': Dc = Gn.Dg; Bc = (S.B @ Gn.G).tocsr(); inv = Gn.inv
    else: Dc = S.Dh; Bc = S.B.tocsr(); inv = S.inv
    Rb = np.zeros((S.nrow // 4, 4, 4)); cp = {}; cache = {}; low = []; nmax = 0
    for k in range(S.L + 1):
        p, keys = fc.lat_patches('cell', S.n[k], S.sz[k], inv)
        for q, key in zip(p, keys): cp[(k, key)] = q
    for e, (K, x) in enumerate(S.leaf):
        B4 = Bc[4 * e:4 * e + 4]; keys = [(k, tuple((np.array(x) >> (K - k)) - S.o[k])) for k in range(K + 1)]; keys = [q for q in keys if q in cp]
        if mode == 'fine': keys = keys[-1:]
        if mode == 'chain' and len(keys) > 1:
            q = np.unique(np.concatenate([cp[key] for key in keys])); nmax = max(nmax, len(q)); Wl = [fc.patch_T(Dc, q)[0].T @ B4[:, q].toarray().T]
        else:
            for key in keys:
                if key not in cache: cache[key] = fc.patch_T(Dc, cp[key])[0]
            Wl = [cache[key].T @ B4[:, cp[key]].toarray().T for key in keys]
        W = np.vstack(Wl); nz = np.flatnonzero((W**2).sum(0) > 0); Rw = np.linalg.qr(W[:, nz], mode='r'); Ti = sla.solve_triangular(Rw, np.eye(len(nz)), check_finite=False); Rb[e][np.ix_(nz, nz)] = Ti @ Ti.T; low.append((np.diag(Rw)**2).min())
    S.Rb = Rb; S.sch_low = float(min(low)); return nmax
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--m', type=float, default=2.); A('--r', type=float, default=100.); A('--do', default='a,b,c'); A('--maxit', type=int, default=400)
    A('--outer', type=int, default=150); A('--itol', type=float, default=1e-12); A('--out', default=''); A('--metric', default='rig:sum'); a = ap.parse_args(); res = dict(vars(a)); t0 = time.time(); out = a.out or 'out/sp_p%d_L%d.json' % (a.pose, a.lev)
    def save(): res['wall'] = time.time() - t0; json.dump(res, open(out, 'w'), indent=0)
    S, S2 = f1.build(a.pose, a.lev, a.m, a.r); Gn = dev.Gen2(S, S2, 'cell+star', 1); del S2; cyc = Gn.cycle; tm = time.time()
    if a.metric == 'rig:sum': S.metric()
    else: res['metric_nmax'] = int(metric_var(S, Gn, *a.metric.split(':')))
    res['t_metric'] = time.time() - tm; F0 = refs.drag(3, 7, 3.9); sc = 1 / np.sqrt(S.diag); rhs = S.rhs()
    rng = poses.load_rng(a.pose); nk = S.Dh.shape[0] - S.nrow; xi = np.zeros(S.Dh.shape[0]); xi[:nk] = rng.standard_normal(nk); br = S.Dht @ xi
    x, it, kap, hist = cg(S.H, cyc, br, maxit=40); res.update(nu=S.nu, ndof=S.ndof, nrow=S.nrow, nleaf=S.nleaf, cond=float(kap), cond_cg=it, t_setup=time.time() - t0); print('setup %.0f s, condition %.3f (CG %d)' % (time.time() - t0, kap, it), flush=True); save()
    Aop = lambda x: [S.H(x[0]) + S.Bt @ S.proj(x[1]), S.proj(S.B @ x[0])]; ninner = [0, 0]
    def inner(b):
        x, it, kap, hist = cg(S.H, cyc, b, tol=a.itol, maxit=300); ninner[0] += it; ninner[1] += 1; return x
    def rep(tag, x, hist, tr, trs, dr, t):
        Fend = dr[-1]; own = first(hist, 1e-8); q = dict(steps_own=own, steps_true=first(tr, 1e-8), steps_true_scaled=first(trs, 1e-8), steps_run=len(hist), true_at_own=float(tr[own - 1]) if own else None, scaled_at_own=float(trs[own - 1]) if own else None,
                 drag_err_pct=float(100 * (Fend / F0 - 1)), drag_off_at_own=float(dr[own - 1] / Fend - 1) if own else None, steps_drag_1e6=int(len(dr) - np.argmax((np.abs(dr / Fend - 1) > 1e-6)[::-1])) + 1 if (np.abs(dr / Fend - 1) > 1e-6).any() else 1, last_true=float(tr[-1]), last_own=float(hist[-1]), t=time.time() - t,
                 own=[float(v) for v in hist[::5]], true=[float(v) for v in tr[::5]], scaled=[float(v) for v in trs[::5]])
        res[tag] = q; print(tag, {k: v for k, v in q.items() if k not in ('own', 'true', 'scaled')}, flush=True); save()
    do = a.do.split(',')
    if 'a' in do:
        t = time.time(); x, hist, tr, trs, dr = minres_true(Aop, lambda v: [cyc(v[0]), S.rowP(v[1])], rhs, 1e-8, a.maxit, sc, 1, S.drag); rep('a', x, hist, tr, trs, dr, t)
    if 'b' in do:
        t = time.time(); u0 = inner(rhs[0]); bS = S.proj(S.B @ u0) - rhs[1]; SA = lambda p: S.proj(S.B @ inner(S.Bt @ S.proj(p)))
        p, m, hist, T, Rv, Zv = pcg_lanczos(SA, S.rowP, bS, 1e-8, a.outer); ev, V = np.linalg.eigh(T); lv, rel, edge, nextto = leafinfo(S)
        q = dict(steps=m, last=float(hist[-1]), ev_min=float(ev[0]), ev_max=float(ev[-1]), cond=float(ev[-1] / ev[0]), ev=[float(v) for v in ev], inner_mean=ninner[0] / max(ninner[1], 1), t=time.time() - t)
        u = inner(rhs[0] - S.Bt @ S.proj(p)); q['drag_err_pct'] = 100 * (S.drag(u) / F0 - 1); xx = [u, S.proj(p)]; rr = [c - d for c, d in zip(rhs, Aop(xx))]; q['true'] = float(np.sqrt(sum(dot(c, c) for c in rr) / sum(dot(c, c) for c in rhs)))
        for nm, j in (('low', 0), ('low2', 1), ('high', m - 1), ('high2', m - 2)):
            if j < 0 or j >= m: continue
            v = V[:, j] @ Zv; rho = V[:, j] @ Rv; sh = (v * rho).reshape(-1, 4).sum(1); sh /= sh.sum(); top = np.argsort(-sh)[:6]
            q[nm] = dict(ev=float(ev[j]), by_level=[float(sh[lv == k].sum()) for k in range(S.L + 1)], cut=float(sh[rel < 1 - 1e-9].sum()), small=float(sh[rel < 1e-3].sum()), edge=float(sh[edge].sum()), nextto=float(sh[nextto].sum()), row0=float((v * rho).reshape(-1, 4)[:, 0].sum() / (v * rho).sum()),
                         leaves_for_half=int(np.searchsorted(np.cumsum(np.sort(sh)[::-1]), .5) + 1), top=[dict(share=float(sh[e]), level=int(lv[e]), piece=float(rel[e]), edge=bool(edge[e]), nextto=bool(nextto[e])) for e in top])
        res['b'] = q; print('b', {k: v for k, v in q.items() if k != 'ev'}, flush=True); save()
    if 'c' in do:
        t = time.time(); ninner[:] = [0, 0]; x, hist, tr, trs, dr = minres_true(Aop, lambda v: [inner(v[0]), S.rowP(v[1])], rhs, 1e-8, a.outer, sc, 1, S.drag); rep('c', x, hist, tr, trs, dr, t); res['c']['inner_mean'] = ninner[0] / max(ninner[1], 1); save()
    print('done %.0f s' % (time.time() - t0))
if __name__ == '__main__': main()
