"""rw.py (S3F): the rows of the leaf system by themselves and with one cycle a step. python rw.py POSE LEVELS [--h 1 --m 3 --ecc 3.97] [--r 100] [--metric alive] [--do b,c,one,gm]
Built on lf.py (S3E's leaf system, alive row metric, node patches: unchanged). The velocity cycle is always S3E's set C (the cycle through interpolation, wrapped in node patches).
 b  : CG on the Schur complement proj B H^-1 B' proj with the row metric, H^-1 by inner CG to --itol with the cycle; the Lanczos spectrum of (metric x Schur complement);
      for the 3 lowest and 3 highest Ritz vectors: where they live (by leaf: level, piece, local gap = distance to the sphere + distance to the cavity at the leaf's centre,
      in units of the smallest gap), their share of the constant rows, and their share of the multiplier's energy p'(B H^-1 B')p.
 c  : MINRES on the saddle system with the velocity block exact (the same inner CG), true residual every step.
 one: MINRES, one cycle a step (S3E's set C when --metric alive), true residual every step.
 gm : right-preconditioned GMRES with a block-triangular arrangement, one cycle a step (see gmres below).
Every count is to a TRUE residual of 1e-8 (|rhs - A x| / |rhs|, Euclidean). Velocity cycles are counted for every arm."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time, json, argparse, resource
import fd, lf, dev, poses, refs
from solve import cg
from sp import minres_true, first, pcg_lanczos, leafinfo
import met

def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20

def leafgeo(S):
    """per leaf: the local gap at the cell's centre (distance to sphere 0 + distance to the cavity) and the distance of the centre from the line of centres"""
    lv = np.array([K for K, x in S.leaf]); hk = S.h0 / 2.**lv; c = S.org[None] + hk[:, None] * (np.array([x for K, x in S.leaf]) + 0.5)
    d1 = np.linalg.norm(c - S.C[0], axis=1) - S.R[0]; d2 = S.R[1] - np.linalg.norm(c - S.C[1], axis=1); ax = S.C[0] - S.C[1]; ax = ax / np.linalg.norm(ax)
    q = c - S.C[1]; rho = np.linalg.norm(q - np.outer(q @ ax, ax), axis=1); side = q @ ax
    return d1 + d2, rho, side, hk

def modes(S, ev, V, Zv, Rv, gap, tags=(('low', 0), ('low2', 1), ('low3', 2), ('high', -1), ('high2', -2), ('high3', -3))):
    lv, rel, edge, nextto = leafinfo(S); gl, rho, side, hk = leafgeo(S); m = len(ev); out = {}; g = gl / gap; bins = [0, 2, 4, 8, 16, 1e9]
    en = V[0]**2 / ev; en = en / en.sum()                                  # share of the multiplier's energy p'(B H^-1 B')p carried by each Ritz vector
    for tg, j in tags:
        if abs(j) > m or (j >= 0 and j >= m): continue
        v = V[:, j] @ Zv; rr = V[:, j] @ Rv; e4 = (v * rr).reshape(-1, 4); sh = e4.sum(1); sh /= sh.sum(); l2 = (v.reshape(-1, 4)**2).sum(1); l2 /= l2.sum(); top = np.argsort(-l2)[:4]
        film = side > 0                                                    # the half of the cavity on the film's side of the cavity's centre
        out[tg] = dict(ev=float(ev[j]), energy_share=float(en[j]), row0=float((v.reshape(-1, 4)[:, 0]**2).sum() / (v**2).sum()), row0_sh=float(e4[:, 0].sum() / e4.sum()),
                       l2_by_level=[float(l2[lv == k].sum()) for k in range(S.L + 1)], sh_by_level=[float(sh[lv == k].sum()) for k in range(S.L + 1)],
                       l2_by_gap=[float(l2[(g >= a) & (g < b) & film].sum()) for a, b in zip(bins[:-1], bins[1:])], sh_by_gap=[float(sh[(g >= a) & (g < b) & film].sum()) for a, b in zip(bins[:-1], bins[1:])],
                       l2_small=float(l2[rel < 1e-3].sum()), sh_small=float(sh[rel < 1e-3].sum()), l2_edge=float(l2[edge | nextto].sum()), leaves_for_half=int(np.searchsorted(np.cumsum(np.sort(l2)[::-1]), .5) + 1),
                       rho_mean=float((l2 * rho).sum()), top=[dict(l2=float(l2[e]), sh=float(sh[e]), level=int(lv[e]), piece=float(rel[e]), gap=float(g[e]), rho=float(rho[e]), edge=bool(edge[e]), nextto=bool(nextto[e])) for e in top])
    out['leaves_by_gap'] = [int(((g >= a) & (g < b) & (side > 0)).sum()) for a, b in zip(bins[:-1], bins[1:])]; out['leaves_by_level'] = [int((lv == k).sum()) for k in range(S.L + 1)]
    return out

def gmres(A, Pinv, b, tol=1e-8, maxit=300, drag=None, restart=0):
    """Right-preconditioned flexible GMRES (Gram-Schmidt twice) on pairs; the TRUE residual is evaluated every step from the iterate itself. restart = m: the directions are
    thrown away every m steps and the loop starts again from the true residual (0: all kept). Returns x, own, true, drag (one entry a step = a preconditioner call)."""
    n0 = len(b[0]); cat = lambda v: np.concatenate(v); spl = lambda y: [y[:n0], y[n0:]]; bb = cat(b); nb = np.linalg.norm(bb); own = []; tr = []; dr = []; x0 = np.zeros_like(bb); x = spl(x0); r0 = bb.copy(); m = restart or maxit
    while len(tr) < maxit:
        beta = np.linalg.norm(r0); Q = [r0 / beta]; Z = []; Hm = np.zeros((m + 1, m)); done = False
        for k in range(min(m, maxit - len(tr))):
            z = cat(Pinv(spl(Q[k]))); Z.append(z); w = cat(A(spl(z)))
            for i in range(k + 1): Hm[i, k] = Q[i] @ w; w = w - Hm[i, k] * Q[i]
            for i in range(k + 1): c = Q[i] @ w; Hm[i, k] += c; w = w - c * Q[i]                   # a second pass: orthogonal to rounding
            Hm[k + 1, k] = np.linalg.norm(w); Q.append(w / Hm[k + 1, k] if Hm[k + 1, k] > 0 else w)
            e1 = np.zeros(k + 2); e1[0] = beta; y, *_ = np.linalg.lstsq(Hm[:k + 2, :k + 1], e1, rcond=None); own.append(float(np.linalg.norm(e1 - Hm[:k + 2, :k + 1] @ y) / nb))
            xv = x0 + sum(c * zz for c, zz in zip(y, Z)); x = spl(xv); res = bb - cat(A(x)); tr.append(float(np.linalg.norm(res) / nb)); dr.append(drag(x[0]) if drag else 0.)
            if tr[-1] < tol or not np.isfinite(tr[-1]) or Hm[k + 1, k] == 0: done = True; break
        if done: break
        x0 = xv; r0 = res
    return x, np.array(own), np.array(tr), np.array(dr)

def bicgstab(A, Pinv, b, tol=1e-8, maxit=200, drag=None):
    """Right-preconditioned BiCGStab on pairs: 2 preconditioner calls a step, 7 vectors. The TRUE residual is formed from the iterate after each half step. Returns x, true (one entry a call), drag."""
    n0 = len(b[0]); cat = lambda v: np.concatenate(v); spl = lambda y: [y[:n0], y[n0:]]; bb = cat(b); nb = np.linalg.norm(bb); x = np.zeros_like(bb); r = bb.copy(); rh = r.copy(); rho = al = om = 1.; v = np.zeros_like(bb); p = np.zeros_like(bb); tr = []; dr = []
    for k in range(maxit):
        rn = rh @ r; be = (rn / rho) * (al / om); rho = rn; p = r + be * (p - om * v); ph = cat(Pinv(spl(p))); v = cat(A(spl(ph))); al = rho / (rh @ v); s = r - al * v
        xh = x + al * ph; tr.append(float(np.linalg.norm(bb - cat(A(spl(xh)))) / nb)); dr.append(drag(xh[:n0]) if drag else 0.)
        if tr[-1] < tol or not np.isfinite(tr[-1]): x = xh; break
        sh = cat(Pinv(spl(s))); t = cat(A(spl(sh))); om = (t @ s) / (t @ t); x = xh + om * sh; r = s - om * t
        tr.append(float(np.linalg.norm(bb - cat(A(spl(x)))) / nb)); dr.append(drag(x[:n0]) if drag else 0.)
        if tr[-1] < tol or not np.isfinite(tr[-1]): break
    return spl(x), np.array(tr), np.array(dr)

def bpcg(Lf, S, cyc_s, mp, b, tol=1e-8, maxit=300, drag=None):
    """Bramble-Pasciak: CG on P^-1 A, P = [A0 0; B -C^], in the inner product [(H - A0) u, v] + [C^ p, q]; A0^-1 = cyc_s (the cycle scaled so that A0 < H), C^-1 = mp.
    A0 and C^ are never applied: for w = P^-1 v the products A0 w_u = v_u and C^ w_p = B w_u - v_p are kept beside w. One cycle and two H products a step."""
    H = Lf.H; Bt = lambda p: Lf.Bt @ S.proj(p); B = lambda u: S.proj(Lf.B @ u); Aop = lambda x: [H(x[0]) + Bt(x[1]), B(x[0])]; nb = np.sqrt(b[0] @ b[0] + b[1] @ b[1])
    def prec(v): wu = cyc_s(v[0]); t = B(wu) - v[1]; return [wu, mp(t)], [H(wu) - v[0], t]            # w, and ((H - A0) w_u, C^ w_p)
    x = [np.zeros_like(u) for u in b]; r, ar = prec(b); d = [u.copy() for u in r]; rr = ar[0] @ r[0] + ar[1] @ r[1]; tr = []; dr = []; neg = 0
    for k in range(maxit):
        w, aw = prec(Aop(d)); dKd = aw[0] @ d[0] + aw[1] @ d[1]; neg += dKd <= 0 or rr <= 0; al = rr / dKd
        x = [u + al * v for u, v in zip(x, d)]; r = [u - al * v for u, v in zip(r, w)]; ar = [u - al * v for u, v in zip(ar, aw)]
        res = [u - v for u, v in zip(b, Aop(x))]; tr.append(float(np.sqrt(res[0] @ res[0] + res[1] @ res[1]) / nb)); dr.append(drag(x[0]) if drag else 0.)
        if tr[-1] < tol or not np.isfinite(tr[-1]): break
        rn = ar[0] @ r[0] + ar[1] @ r[1]; d = [u + (rn / rr) * v for u, v in zip(r, d)]; rr = rn
    return x, np.array(tr), np.array(dr), int(neg)

def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--doff', default='0,0,0'); A('--m', type=float, default=2.); A('--r', type=float, default=100.); A('--h', type=float, default=2.); A('--ecc', type=float, default=3.9)
    A('--do', default='b,c'); A('--maxit', type=int, default=400); A('--outer', type=int, default=200); A('--itol', type=float, default=1e-12); A('--metric', default='alive'); A('--leafpatch', default='node'); A('--gm', default='upper'); A('--budget', type=float, default=3000.); A('--gmax', type=int, default=150); A('--bpsf', default='0.9,0.5'); A('--grestart', default=''); A('--load', default=''); A('--out', default=''); a = ap.parse_args()
    res = dict(vars(a)); t0 = time.time(); out = a.out or 'out/rw_p%d_L%d.json' % (a.pose, a.lev); do = a.do.split(','); gap = 4 - a.ecc; res['gap'] = gap
    def save(): res['wall'] = time.time() - t0; res['peak_gib'] = peak(); json.dump(res, open(out, 'w'), indent=0)
    S, S2, d = lf.build(a.pose, a.lev, a.m, a.r, [float(v) for v in a.doff.split(',')], a.h, a.ecc, two=False); F0 = refs.drag(3, 7, a.ecc); Lf = lf.Leaf(S, d)
    G_, inv, added = dev.build_G(S, 0, 0, closed=2); ngen = G_.shape[1]; Tm = Lf.T(inv, ngen); Dz = (Lf.D @ Tm).tocsc(); Dz.eliminate_zeros(); nz = np.diff(Dz.indptr) > 0; del Dz, Tm
    new = np.full(ngen, -1, np.int64); new[nz] = np.arange(nz.sum()); inv = np.where(inv >= 0, new[np.maximum(inv, 0)], -1); ngen = int(nz.sum()); Dv = lf.Dev(S, Lf, inv, ngen)
    if a.leafpatch == 'node': pl_ = lf.node_patches(S, Lf); Dv.cyc = lf.Wrap(Lf, pl_, Dv.cyc); res.update(leafpatches=len(pl_), leafpatch_max=max(len(p) for p in pl_), leafpatch_store_GB=float(sum(len(p)**2 for p in pl_) * 8 / 2**30))
    ncyc = [0]; cyc0 = Dv.cyc
    def cyc(b_): ncyc[0] += 1; return cyc0(b_)
    lv, rel, edge, nextto = leafinfo(S); gl, rho, side, hk = leafgeo(S)
    res.update(n_leaf=Lf.n, nrow=S.nrow, nleaf=S.nleaf, ngen=ngen, t_setup=time.time() - t0, piece_min_rel=float(rel.min()), film_leaves=int(((gl / gap < 4) & (side > 0)).sum()), cells_across=float(gap / hk.min())); print({k: v for k, v in res.items()}, flush=True); save()
    rng = poses.load_rng(a.pose); xi = np.zeros(Lf.D.shape[0]); xi[:Lf.nk] = rng.standard_normal(Lf.nk); br = Lf.Dt @ xi
    try: x, it, kap, hist = cg(Lf.H, cyc, br, maxit=40); res['cond'] = float(kap); print('cond', kap, it, flush=True)
    except Exception as e: res['cond'] = float('nan'); res['cond_failed'] = type(e).__name__; print('cond failed', type(e).__name__, flush=True)
    t = time.time(); mp, info = met.make(a.metric, S, Lf, a.r); res['metric_info'] = info; res['t_metric'] = time.time() - t; print('metric', a.metric, info, '%.0f s' % res['t_metric'], flush=True); save()
    rhs = Lf.rhs(); nin = [0, 0]
    if a.load.startswith('random'): rg = np.random.default_rng(int(a.load[7:] or 1)); rhs = Lf.A([rg.standard_normal(len(rhs[0])), S.proj(rg.standard_normal(len(rhs[1])))])      # another load: the operator applied to a white-noise pair, so that it is consistent (D has dependent columns: white noise itself is not in H's range); the drag printed then means nothing
    def inner(b_):
        if time.time() - t0 > a.budget: raise TimeoutError('over the time budget of %.0f s' % a.budget)
        x, it, kap, hist = cg(Lf.H, cyc, b_, tol=a.itol, maxit=300); nin[0] += it; nin[1] += 1; return x
    def guard(tag, fn):
        try: fn()
        except TimeoutError as e: res[tag] = 'failed: ' + str(e) + ' (inner mean %.1f over %d solves)' % (nin[0] / max(nin[1], 1), nin[1]); print(tag, res[tag], flush=True); save()
        except Exception as e: res[tag] = 'failed: ' + type(e).__name__ + ' ' + str(e)[:120]; print(tag, res[tag], flush=True); save()
    def do_b():
        t = time.time(); ncyc[0] = 0; nin[:] = [0, 0]; u0 = inner(rhs[0]); bS = S.proj(Lf.B @ u0) - rhs[1]
        p, m_, hist, Tm_, Rv, Zv = pcg_lanczos(lambda p: S.proj(Lf.B @ inner(Lf.Bt @ S.proj(p))), mp, bS, 1e-8, a.outer); ev, V = np.linalg.eigh(Tm_)
        u = inner(rhs[0] - Lf.Bt @ S.proj(p)); xx = [u, S.proj(p)]; rr = [c_ - d_ for c_, d_ in zip(rhs, Lf.A(xx))]; tru = float(np.sqrt(sum(c_ @ c_ for c_ in rr) / sum(c_ @ c_ for c_ in rhs)))
        z = dict(steps=m_, last=float(hist[-1]), true_saddle=tru, ev_min=float(ev[0]), ev_max=float(ev[-1]), cond=float(ev[-1] / ev[0]), ev=[float(v) for v in ev], inner_mean=nin[0] / max(nin[1], 1), cycles=ncyc[0], drag_err_pct=float(100 * (Lf.drag(u) / F0 - 1)), t=time.time() - t)
        z['modes'] = modes(S, ev, V, Zv, Rv, gap); res['b'] = z; print('b', {k: v for k, v in z.items() if k not in ('ev', 'modes')}, flush=True)
        for k in ('low', 'low2', 'high', 'high2'):
            if k in z['modes']: print(' ', k, {kk: vv for kk, vv in z['modes'][k].items() if kk != 'top'}, '\n     top', z['modes'][k]['top'][:2], flush=True)
        save()
    if 'b' in do: guard('b', do_b)
    def rep(tag, x, own, tr, dr, t, extra=None):
        i = int(np.nanargmin(tr)); z = dict(steps_true=first(tr, 1e-8), steps_own=first(own, 1e-8), run=len(own), min_true=float(tr[i]), last_true=float(tr[-1]), cycles=ncyc[0], drag_err_pct=float(100 * (dr[-1] / F0 - 1)), true=[float(v) for v in tr], own=[float(v) for v in own], t=time.time() - t)
        if extra: z.update(extra)
        res[tag] = z; print(tag, {k: v for k, v in z.items() if k not in ('true', 'own')}, flush=True); save()
    def do_c():
        t = time.time(); ncyc[0] = 0; nin[:] = [0, 0]; x, hist, tr, trs, dr = minres_true(Lf.A, lambda v: [inner(v[0]), mp(v[1])], rhs, 1e-8, a.outer, None, 1, Lf.drag); rep('c', x, hist, tr, dr, t, dict(inner_mean=nin[0] / max(nin[1], 1)))
    if 'c' in do: guard('c', do_c)
    def do_one():
        t = time.time(); ncyc[0] = 0; x, hist, tr, trs, dr = minres_true(Lf.A, lambda v: [cyc(v[0]), mp(v[1])], rhs, 1e-8, a.maxit, None, 1, Lf.drag); rep('one', x, hist, tr, dr, t)
    if 'one' in do: guard('one', do_one)
    def do_gm(kind):
        t = time.time(); ncyc[0] = 0; x, own, tr, dr = gmres(Lf.A, met.tri(kind, Lf, S, cyc, mp), rhs, 1e-8, a.gmax, Lf.drag); rep('gm_' + kind, x, own, tr, dr, t)
    if 'gm' in do:
        for kind in a.gm.split(','): guard('gm_' + kind, lambda: do_gm(kind))
    def do_gr(m_):
        t = time.time(); ncyc[0] = 0; x, own, tr, dr = gmres(Lf.A, met.tri('upper', Lf, S, cyc, mp), rhs, 1e-8, a.gmax, Lf.drag, restart=m_); rep('gr_%d' % m_, x, own, tr, dr, t)
    for m_ in [int(v) for v in a.grestart.split(',') if v]: guard('gr_%d' % m_, lambda: do_gr(m_))
    def do_bp(sf):
        t = time.time(); ncyc[0] = 0; dl = sf / res['cond']; x, tr, dr, neg = bpcg(Lf, S, lambda v: cyc(v) / dl, mp, rhs, 1e-8, a.gmax, Lf.drag); rep('bp_%g' % sf, x, tr, tr, dr, t, dict(delta=dl, negative=neg))
    def do_bi():
        t = time.time(); ncyc[0] = 0; x, tr, dr = bicgstab(Lf.A, met.tri('upper', Lf, S, cyc, mp), rhs, 1e-8, a.gmax, Lf.drag); rep('bi_upper', x, tr, tr, dr, t)
    if 'bi' in do: guard('bi_upper', do_bi)
    if 'bp' in do:
        for sf in a.bpsf.split(','): guard('bp_' + sf, lambda: do_bp(float(sf)))
    if 'sci' in do:                                                           # a second implementation of the outer loop: scipy's GMRES with the same upper arrangement; the TRUE residual from its iterates
        import scipy.sparse.linalg as spl
        n0 = Lf.n; N = n0 + S.nrow; spl_ = lambda y: [y[:n0], y[n0:]]; cat = np.concatenate; Pi = met.tri('upper', Lf, S, cyc, mp); bb = cat(rhs); nb = np.linalg.norm(bb); tr = []
        Aop = spl.LinearOperator((N, N), matvec=lambda y: cat(Lf.A(spl_(y)))); Mop = spl.LinearOperator((N, N), matvec=lambda y: cat(Pi(spl_(y))))
        def cb(xk): tr.append(float(np.linalg.norm(bb - Aop @ xk) / nb))
        ncyc[0] = 0; x, info_ = spl.gmres(Aop, bb, M=Mop, rtol=1e-11, restart=200, maxiter=1, callback=cb, callback_type='x'); xs = spl_(x)
        res['sci'] = dict(steps_true=first(tr, 1e-8), true=tr, cycles_run=ncyc[0], final_true=float(np.linalg.norm(bb - Aop @ x) / nb), drag_err_pct=float(100 * (Lf.drag(xs[0]) / F0 - 1))); print('sci', {k: v for k, v in res['sci'].items() if k != 'true'}, tr[:3], flush=True); save()
    print('done %.0f s, peak %.2f GiB' % (time.time() - t0, peak()))
if __name__ == '__main__': main()
