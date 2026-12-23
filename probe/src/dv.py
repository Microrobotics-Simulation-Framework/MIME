"""One pose, one level count: the devices of S3D in GENERATING coordinates (dev2.Gen3). python dv.py POSE LEVELS [--doff ..] [--vars base,out,swap] [--metrics rig:sum,gen:fine]
 control: level-wise patches over all nodes, no psi (S3C's control), condition by 40 CG steps;
 each variant (base = S3C's cycle: surface psi + face patches; out = + outside cell patches; swap = the parent replaced by its psi; swapout = both):
   |psi| / |parent|; the cycle's condition in generating coordinates (and, for base, mapped back to the rig's unknowns as S3C ran it);
   the saddle solve by MINRES in generating coordinates, one cycle a step, the TRUE residual every step, run until the TRUE residual is under 1e-8."""
import numpy as np, sys, time, json, argparse, scipy.linalg as sla, fd, fc, dev, dev2, poses, refs
from solve import cg
from sp import minres_true, first, pcg_lanczos, leafinfo
def build(pose, L, m=2., r=100., doff=(0, 0, 0), h=2., ecc=3.9):
    O, Dd = poses.poses(); off, d = O[pose] + h * np.array(doff, float), Dd[pose]; mid = O[pose] + (ecc + 3 + (4 - ecc) / 2) * d
    reg = [(mid, m * h / 2**k) for k in range(1, L + 1)]; lk = [h] * (L + 1)
    return fd.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1), fd.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1, bnd=1)
def metric_gen(S, Gn, mode):
    """leaf row metric from the generating system's cell patches: 'sum' over the levels, 'fine' the leaf's own level, 'chain' one patch of every level's cell"""
    Dc = Gn.Dg; Bc = Gn.Bg; inv = Gn.inv; Rb = np.zeros((S.nrow // 4, 4, 4)); cp = {}; cache = {}
    for k in range(S.L + 1):
        p, keys = fc.lat_patches('cell', S.n[k], S.sz[k], inv)
        for q, key in zip(p, keys): cp[(k, key)] = q
    for e, (K, x) in enumerate(S.leaf):
        B4 = Bc[4 * e:4 * e + 4]; keys = [(k, tuple((np.array(x) >> (K - k)) - S.o[k])) for k in range(K + 1)]; keys = [q for q in keys if q in cp]
        if mode == 'fine': keys = keys[-1:]
        if mode == 'chain' and len(keys) > 1: q = np.unique(np.concatenate([cp[key] for key in keys])); Wl = [fc.patch_T(Dc, q)[0].T @ B4[:, q].toarray().T]
        else:
            for key in keys:
                if key not in cache: cache[key] = fc.patch_T(Dc, cp[key])[0]
            Wl = [cache[key].T @ B4[:, cp[key]].toarray().T for key in keys]
        W = np.vstack(Wl); nz = np.flatnonzero((W**2).sum(0) > 0); Rw = np.linalg.qr(W[:, nz], mode='r'); Ti = sla.solve_triangular(Rw, np.eye(len(nz)), check_finite=False); Rb[e][np.ix_(nz, nz)] = Ti @ Ti.T
    return Rb
def minres_own(A, M, b, tol, maxit):
    """sp.minres_true's recurrence, stopped on MINRES's OWN residual (relative to its start); returns x and the own-residual history"""
    add = lambda a, x, c, y: [a * u + c * v for u, v in zip(x, y)]; ip = lambda x, y: sum(float(u @ v) for u, v in zip(x, y))
    x = [np.zeros_like(u) for u in b]; v0 = [np.zeros_like(u) for u in b]; w0 = v0; w1 = v0
    v1 = b; z = M(v1); g = np.sqrt(ip(z, v1)); g0 = g; eta = g; s0 = s1 = 0.0; c0 = c1 = 1.0; gold = 1.0; hist = []
    for k in range(max(maxit, 1)):
        z = [u / g for u in z]; Az = A(z); d = ip(Az, z)
        v2 = add(1, Az, -d / g, v1); v2 = add(1, v2, -g / gold, v0)
        z2 = M(v2); g2 = np.sqrt(max(ip(z2, v2), 0))
        a0 = c1 * d - c0 * s1 * g; a1 = np.hypot(a0, g2); a2 = s1 * d + c0 * c1 * g; a3 = s0 * g
        c2 = a0 / a1; s2 = g2 / a1
        w2 = [(p - a3 * q - a2 * t) / a1 for p, q, t in zip(z, w0, w1)]
        x = add(1, x, c2 * eta, w2); eta = -s2 * eta; hist.append(abs(eta) / g0)
        if hist[-1] < tol or not np.isfinite(hist[-1]): break
        v0, v1, z = v1, v2, z2; gold, g = g, g2; w0, w1 = w1, w2; c0, c1, s0, s1 = c1, c2, s1, s2
    return x, hist
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--doff', default='0,0,0'); A('--m', type=float, default=2.); A('--r', type=float, default=100.); A('--h', type=float, default=2.); A('--ecc', type=float, default=3.9)
    A('--vars', default='base,out,swap'); A('--metrics', default='rig:sum,gen:fine'); A('--maxit', type=int, default=300); A('--control', type=int, default=1); A('--schur', type=int, default=0); A('--restart', type=int, default=0); A('--exact', type=int, default=0); A('--outer', type=int, default=150); A('--out', default=''); a = ap.parse_args()
    res = dict(vars(a)); t0 = time.time(); out = a.out or 'out/dv_p%d_L%d.json' % (a.pose, a.lev)
    def save(): res['wall'] = time.time() - t0; json.dump(res, open(out, 'w'), indent=0)
    S, S2 = build(a.pose, a.lev, a.m, a.r, [float(v) for v in a.doff.split(',')], a.h, a.ecc); F0 = refs.drag(3, 7, a.ecc)
    res.update(origins=[list(map(int, o)) for o in S.o[1:]], n=S.n, ndof=S.ndof, nu=S.nu, nleaf=S.nleaf, piece_min_rel=float((S.piv[:, 0] / np.array([(S.h0 / 2**K)**3 for K, x in S.leaf])).min()), t_rig=time.time() - t0)
    rng = poses.load_rng(a.pose); nk = S.Dh.shape[0] - S.nrow; xi = np.zeros(S.Dh.shape[0]); xi[:nk] = rng.standard_normal(nk); br = S.Dht @ xi
    def cond(Aop, M, b):
        try: x, it, kap, hist = cg(Aop, M, b, maxit=40); return dict(it=it, cond=float(kap) if np.isfinite(kap) and kap > 0 else None, last=float(hist[-1]))
        except Exception as e: return 'failed: ' + type(e).__name__
    if a.control: S.setup('cell+star'); res['control'] = cond(S.H, S.cycle, br); print('control', res['control'], flush=True); save()
    S.metric(); Rb0 = S.Rb.copy()
    for var in a.vars.split(','):
        q = res[var] = {}; t = time.time(); Gn = dev2.Gen3(S, S2, outside='out' in var, swap='swap' in var, block=int(var[-1]) if var[-1] in '12' else 0); rt = Gn.ratio   # base, out, swap, swapout, outb1, outb2, swapoutb1
        q.update(t_setup=time.time() - t, ngen=Gn.ngen, npatch=Gn.npatch, fcheck=Gn.fcheck, ratio_min=float(rt.min()) if len(rt) else None, ratio_b8=int((rt < 1e-8).sum()), ratio_b6=int((rt < 1e-6).sum()), ratio_b4=int((rt < 1e-4).sum()), ratio_b2=int((rt < 1e-2).sum()), npsi=int(len(rt)))
        xg = np.zeros(Gn.Dg.shape[0]); xg[:Gn.Dg.shape[0] - S.nrow] = np.random.default_rng(7).standard_normal(Gn.Dg.shape[0] - S.nrow); q['cond_gen'] = cond(Gn.H, Gn.cyc, Gn.Dgt @ xg)
        if var == 'base': Gt = Gn.G.T.tocsr(); q['cond_mapped'] = cond(S.H, lambda b: Gn.G @ Gn.cyc(Gt @ b), br)
        print(var, {k: v for k, v in q.items()}, flush=True); save(); sc = 1 / np.sqrt(Gn.diag); rhs = Gn.rhs()
        for met in a.metrics.split(','):
            t = time.time(); S.Rb = Rb0 if met == 'rig:sum' else metric_gen(S, Gn, met.split(':')[1]); tm = time.time() - t; t = time.time()
            if a.schur:
                nin = [0, 0]
                def inner(b):
                    x, it, kap, hist = cg(Gn.H, Gn.cyc, b, tol=1e-12, maxit=300); nin[0] += it; nin[1] += 1; return x
                try:
                    u0 = inner(rhs[0]); bS = S.proj(Gn.Bg @ u0) - rhs[1]; p, m_, hist, T, Rv, Zv = pcg_lanczos(lambda p: S.proj(Gn.Bg @ inner(Gn.Bgt @ S.proj(p))), S.rowP, bS, 1e-8, a.outer); ev, V = np.linalg.eigh(T); lv, rel, edge, nextto = leafinfo(S)
                    z = dict(steps=m_, last=float(hist[-1]), ev_min=float(ev[0]), ev_max=float(ev[-1]), cond=float(ev[-1] / ev[0]), ev=[float(v) for v in ev], inner_mean=nin[0] / max(nin[1], 1), t_metric=tm, t=time.time() - t)
                    for nm, j in (('low', 0), ('low2', 1), ('high', m_ - 1), ('high2', m_ - 2), ('high3', m_ - 3)):
                        if j < 0 or j >= m_: continue
                        v = V[:, j] @ Zv; rho = V[:, j] @ Rv; sh = (v * rho).reshape(-1, 4).sum(1); sh /= sh.sum(); top = np.argsort(-sh)[:4]
                        z[nm] = dict(ev=float(ev[j]), by_level=[float(sh[lv == k].sum()) for k in range(S.L + 1)], small=float(sh[rel < 1e-3].sum()), edge=float(sh[edge].sum()), nextto=float(sh[nextto].sum()), row0=float((v * rho).reshape(-1, 4)[:, 0].sum() / (v * rho).sum()),
                                     leaves_for_half=int(np.searchsorted(np.cumsum(np.sort(sh)[::-1]), .5) + 1), top=[dict(share=float(sh[e]), level=int(lv[e]), piece=float(rel[e]), edge=bool(edge[e]), nextto=bool(nextto[e])) for e in top])
                except Exception as e: z = 'failed: ' + type(e).__name__
                q['schur_' + met] = z; print(var, met, 'schur', {k: v for k, v in z.items() if k != 'ev'} if isinstance(z, dict) else z, flush=True); save(); continue
            if a.restart:                                                         # MINRES stopped on its OWN residual, then restarted on the TRUE residual until that is under 1e-8
                try:
                    Mop = lambda v: [Gn.cyc(v[0]), S.rowP(v[1])]; nb = np.sqrt(sum(u @ u for u in rhs)); x = [np.zeros_like(u) for u in rhs]; rr = rhs; seg = []; tot = 0; tru = 1.0
                    for it in range(a.restart + 1):                   # true residual checked every step; stop on it; restart when the own residual is under a tenth of what is asked and the true one is not
                        ts = min(1e-8 / tru, 0.5); dx, hh, tr_, trs_, dr_ = minres_true(Gn.A, Mop, rr, ts, a.maxit - tot, None, 1, None, own_stop=0.1 * ts); tot += len(hh); x = [u + v for u, v in zip(x, dx)]; Ax = Gn.A(x); rr = [u - v for u, v in zip(rhs, Ax)]
                        tru = float(np.sqrt(sum(u @ u for u in rr)) / nb); seg.append((len(hh), tru))
                        if tru < 1e-8 or tot >= a.maxit or not np.isfinite(tru): break
                    z = dict(steps_true=tot if tru < 1e-8 else None, run=tot, segments=seg, restarts=len(seg) - 1, last_true=tru, drag_err_pct=float(100 * (Gn.drag(x[0]) / F0 - 1)), t_metric=tm, t=time.time() - t)
                except Exception as e: z = 'failed: ' + type(e).__name__
                q['sad_' + met] = z; print(var, met, z, flush=True); save(); continue
            try:
                vel = (lambda b: cg(Gn.H, Gn.cyc, b, tol=1e-10, maxit=300)[0]) if a.exact else Gn.cyc                      # --exact 1: the velocity block solved to 1e-10 inside every step
                x, hist, tr, trs, dr = minres_true(Gn.A, lambda v: [vel(v[0]), S.rowP(v[1])], rhs, 1e-8, a.maxit, sc, 1, Gn.drag); own = first(hist, 1e-8)
                z = dict(steps_own=own, steps_true=first(tr, 1e-8), steps_scaled=first(trs, 1e-8), run=len(hist), true_at_own=float(tr[own - 1]) if own else None, last_true=float(tr[-1]), last_own=float(hist[-1]), drag_err_pct=float(100 * (dr[-1] / F0 - 1)), t_metric=tm, t=time.time() - t)
            except Exception as e: z = 'failed: ' + type(e).__name__
            q['sad_' + met] = z; print(var, met, z, flush=True); save()
        del Gn
    print('done %.0f s' % (time.time() - t0))
if __name__ == '__main__': main()
