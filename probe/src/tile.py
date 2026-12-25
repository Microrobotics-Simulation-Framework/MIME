"""tile.py out.jsonl case pose.. key=val: additive Schwarz on tiles of leaves with 0/1 weights, put-backs on shared unknowns,
coarse part = corners, edge functionals, selected local eigenfunctions; dense spectrum checks in an orthonormal basis of the rows' kernel.
keys: H ox oy tau cut dep pb(E/T) wt mass ctl(0/1) big(0/1: no eigenvectors, no cheb) irr"""
import sys, json, time, numpy as np, scipy.linalg as sl, scipy.sparse as sp
import rigsys, drv, boxq, bench_cases as bc

def mk(cid, pose):
    k, *z = cid.split(':'); z = [float(v) for v in z] if k in ('two', 'big', 'three') else z
    if k not in ('two', 'big', 'three'): return rigsys.RigSys(rigsys.make(cid, pose, 0, 1e-4, 10, 'none'))
    base = dict(bc.CASES['C1.g0.01'], poses={})
    if k == 'two': g, R = z[0], z[1]; th = z[2] if len(z) > 2 else 0.; d = (R + g / 2) * np.array([np.cos(th), np.sin(th)]); c0 = np.array([0., 12.]); case = dict(base, bodies=[bc.Disc(c0 - d, R), bc.Disc(c0 + d, R)])
    if k == 'three': g, R = z[0], z[1]; case = dict(base, bodies=[bc.Disc((-(2 * R + g), R + g), R), bc.Disc((0, R + g), R), bc.Disc((2 * R + g, R + g), R)])
    if k == 'big': a, b, R = z[0], z[1], z[2]; g = z[3] if len(z) > 3 else 1.; case = dict(base, box=bc.Box(-a, a, 0, b), bodies=[bc.Disc((0, R + g), R)])
    po = drv.pose_of(pose, case, 1.); p = boxq.BP(case, 1., po, lambda p, X, hp: np.zeros(len(X), bool), 0, 1e-4, 10); p.assemble('BKS'); return rigsys.RigSys(p)

def nullsp(M, cut=1e-10):
    """right null space, left null space, pseudo-inverse pieces, and both sides of the rank gap (relative)"""
    if M.shape[1] == 0: return np.zeros((0, 0)), np.eye(M.shape[0]), (np.zeros((M.shape[0], 0)), np.zeros(0), np.zeros((0, 0))), (None, None)
    U, s, Vt = sl.svd(M, full_matrices=True); s0 = s[0] if len(s) and s[0] > 0 else 1.; r = int((s > cut * s0).sum())
    gap = (float(s[r - 1] / s0) if r else None, float(s[r] / s0) if r < len(s) else 0.)
    return Vt[r:].T, U[:, r:], (U[:, :r], s[:r], Vt[:r].T), gap
def steps(lo, hi, tol=1e-8):
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1))))
def cheb(A, M, a, b, N, xs, more=(1, 2)):
    f = A @ xs; e0 = xs @ f; th = (b + a) / 2; de = (b - a) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros(len(A)); r = f.copy(); d = M @ r / th; out = []
    for k in range(1, max(more) * N + 1):
        x += d; r -= A @ d; rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * (M @ r); rho = rn
        if k in [j * N for j in more]: e = x - xs; out.append(float(np.sqrt(abs(e @ (A @ e)) / e0)))
    return out

def go(out, cid, pose, H=6, ox=0, oy=0, tau=2., cut=1e-12, dep=1, pb='E', wt=.5, mass=0., ctl=1, big=0, seed=1, irr=0, ctl2=0):
    t0 = time.time(); H, ox, oy, dep = int(H), int(ox), int(oy), int(dep); q = mk(cid, pose); n = q.n; nl = len(q.lf)
    irr = int(irr); o = dict(case=cid, pose=pose, irr=irr, H=H, ox=ox, oy=oy, tau=tau, cut=cut, dep=dep, pb=pb, wt=wt, mass=mass, n=n, leaves=nl, tiny=float(q.p.pc.min()))
    B = q.B.toarray(); B /= np.maximum(np.linalg.norm(B, axis=1), 1e-300)[:, None]
    dofs = [np.asarray(l['dof']) for l in q.lf]; mult = np.bincount(np.concatenate(dofs), minlength=n)
    Rl = [np.vstack([l['R'], np.diag(np.sqrt(mass / mult[d]))]) if mass else l['R'] for l, d in zip(q.lf, dofs)]
    rp = np.cumsum([0] + [len(R) for R in Rl]); Rs = sp.csr_matrix((np.concatenate([R.ravel() for R in Rl]), (np.concatenate([np.repeat(np.arange(rp[c], rp[c + 1]), len(d)) for c, d in enumerate(dofs)]), np.concatenate([np.tile(d, len(R)) for R, d in zip(Rl, dofs)]))), (rp[-1], n))
    Rrows = lambda cs: np.concatenate([np.arange(rp[c], rp[c + 1]) for c in cs]); Brows = lambda cs: np.concatenate([[3 * c, 3 * c + 1, 3 * c + 2] for c in cs])
    lof = [[] for _ in range(n)]
    for c, d in enumerate(dofs):
        for u in d: lof[u].append(c)
    # the rows' kernel, orthonormal
    Zg, _, _, gapB = nullsp(B); m = Zg.shape[1]; o.update(m=m, gapB=gapB, kern_extra=m - (n - B.shape[0])); Kz = Rs @ Zg; A = Kz.T @ Kz; del Kz
    # tiles
    ij = np.array([l['ij'] for l in q.lf]); tm = lambda v, on: (2 * (v // (H + 1)) + (v % (H + 1) == H)) if on else v // H   # irr: tiles of H and of 1 leaf in turn (1: in x; 2: in x and y)
    key = [(tm(i - ox, irr >= 1), tm(j - oy, irr >= 2)) for i, j in ij]; tn = {k: a for a, k in enumerate(sorted(set(key)))}; tid = np.array([tn[k] for k in key]); nt = len(tn); tl = [np.flatnonzero(tid == a) for a in range(nt)]
    wid = [int(min(np.ptp(ij[l][:, 0]), np.ptp(ij[l][:, 1])) + 1) for l in tl]; o.update(tiles=nt, tile_leaves=[len(l) for l in tl], minwid=min(wid), nwid1=int(sum(w == 1 for w in wid)))
    ut = [tuple(sorted({int(tid[c]) for c in lof[u]})) for u in range(n)]; ncl = np.array([len(t) for t in ut]); corner = np.flatnonzero(ncl >= 3); edges = {}
    for u in np.flatnonzero(ncl == 2): edges.setdefault(ut[u], []).append(u)
    # put-backs
    ED = {}; gaps = []; resid = 0.; nflux = 0
    for e, ue in sorted(edges.items()):
        ue = np.array(ue); Le = sorted({c for u in ue for c in lof[u]}); Ls = set(Le)
        for _ in range(dep - 1): Ls |= {c for c0 in Ls for u in dofs[c0] for c in lof[u] if tid[c] in e}
        Le = sorted(Ls); ise = np.zeros(n, bool); ise[ue] = True; cand = sorted({int(u) for c in Le for u in dofs[c]}); F = np.array([u for u in cand if not ise[u] and all(c in Ls for c in lof[u])], int)
        br = Brows(Le); Bf = B[np.ix_(br, F)]; Be = B[np.ix_(br, ue)]; Nf, Yl, (U1, s1, V1), g1 = nullsp(Bf); Phi = Yl.T @ Be
        if Phi.shape[0]:
            Up, sp_, Vp = sl.svd(Phi, full_matrices=True); r = int((sp_ > 1e-10).sum()); g2 = (float(sp_[r - 1]) if r else None, float(sp_[r]) if r < len(sp_) else 0.); Ph = Vp[:r]
        else: Ph = np.zeros((0, len(ue))); g2 = (None, None)
        Xp = -(V1 / s1) @ (U1.T @ Be); rr = Rrows(Le); RF = Rs[rr][:, F].toarray(); Re = Rs[rr][:, ue].toarray()
        E = Xp if pb == 'T' or Nf.shape[1] == 0 else Xp - Nf @ np.linalg.lstsq(RF @ Nf, RF @ Xp + Re, rcond=None)[0]
        Pk = np.eye(len(ue)) - Ph.T @ Ph; resid = max(resid, float(abs((Bf @ E + Be) @ Pk).max())); nflux += len(Ph); gaps.append((g1, g2)); ED[e] = dict(ue=ue, F=F, E=E, Ph=Ph)
    o.update(edges=len(ED), nflux=nflux, ncorner=len(corner), putback_rows=resid, gap_put=[min((g[0][0] for g in gaps if g[0][0] is not None), default=None), max((g[0][1] for g in gaps if g[0][1] is not None), default=None)], gap_flux=[min((g[1][0] for g in gaps if g[1][0] is not None), default=None), max((g[1][1] for g in gaps if g[1][1] is not None), default=None)])
    # tiles: local space, piece operator, eigenproblem; patch spaces
    Lrows = [np.eye(n)[corner]]; tag = [('c', -1, np.inf)] * len(corner); M1 = np.zeros((m, m)); info = []; gt = []; isint = lambda a: np.array([ut[u] == (a,) for u in range(n)])
    for e, d in ED.items():
        for k in range(len(d['Ph'])): r = np.zeros(n); r[d['ue']] = d['Ph'][k]; Lrows.append(r[None]); tag.append(('f', -1, np.inf))
    thr = tau / (1 + tau); patches = []
    for a in range(nt):
        Ui = np.array(sorted({int(u) for c in tl[a] for u in dofs[c]})); loc = np.full(n, -1); loc[Ui] = np.arange(len(Ui)); inn = np.array([ut[u] == (a,) for u in Ui]); cons = [B[np.ix_(Brows(tl[a]), Ui)]]; ci = Ui[np.array([len(ut[u]) >= 3 for u in Ui])]; Cc = np.zeros((len(ci), len(Ui))); Cc[np.arange(len(ci)), loc[ci]] = 1; cons.append(Cc)
        my = [(e, d) for e, d in ED.items() if a in e]; Tm = np.zeros((n, len(Ui))); Tm[Ui[inn], np.flatnonzero(inn)] = 1.; Oi = set(Ui[inn].tolist())
        for e, d in my:
            Cf = np.zeros((len(d['Ph']), len(Ui))); Cf[:, loc[d['ue']]] = d['Ph']; cons.append(Cf); w = wt if a == e[0] else 1 - wt; cols = loc[d['ue']]; Tm[d['ue'], cols] += w
            fin = np.array([ut[u] == (a,) for u in d['F']], bool); Tm[np.ix_(d['F'][fin], cols)] += (w - 1) * d['E'][fin]; Tm[np.ix_(d['F'][~fin], cols)] += w * d['E'][~fin]; Oi |= set(d['ue'].tolist()) | set(d['F'].tolist())
        Y, _, _, g = nullsp(np.vstack(cons)); gt.append(g); Oi = np.array(sorted(Oi)); patches.append(Oi)
        if Y.shape[1]:
            Pc = Tm @ Y; lv = sorted({c for u in Oi for c in lof[u]}); Rg = Rs[Rrows(lv)] @ Pc; Rh = Rs[Rrows(tl[a])][:, Ui] @ Y; U, s, Vt = sl.svd(np.vstack([Rg, Rh]), full_matrices=False); kp = s > cut * s[0]
            P_, c_, Qt = sl.svd(U[:len(Rg), kp], full_matrices=False); th = np.clip(c_ ** 2, 0, 1); lam = th / np.maximum(1 - th, 1e-300); sel = np.flatnonzero(th > thr)
            f = (Qt[sel] * s[kp]) @ Vt[kp] @ Y.T; fs = Vt[~kp] @ Y.T
            for k, r_ in zip(sel, f): r = np.zeros(n); r[Ui] = r_; Lrows.append(r[None]); tag.append(('s', a, float(lam[k])))
            for r_ in fs: r = np.zeros(n); r[Ui] = r_; Lrows.append(r[None]); tag.append(('z', a, np.inf))
            hn = int((np.linalg.norm(Rh @ Vt.T, axis=0) < 1e-9 * s[0]).sum())
            info.append(dict(w=int(Y.shape[1]), sel=len(sel), small=int((~kp).sum()), lam_top=float(lam.max()) if len(lam) else None, lam_next=float(lam[len(sel)]) if len(sel) < len(lam) else None, inf=int((th > 1 - 1e-9).sum()), hnull=hn, leaves=len(tl[a]), corner=len(ci)))
        else: info.append(dict(w=0, sel=0, small=0, leaves=len(tl[a]), corner=len(ci), inf=0, hnull=0))
        lv = sorted({c for u in Oi for c in lof[u]}); Ni, _, _, g = nullsp(B[np.ix_(Brows(lv), Oi)]); gt.append(g)
        if Ni.shape[1]:
            X = Zg[Oi].T @ Ni; G = X.T @ A @ X; G = (G + G.T) / 2
            try: M1 += X @ sl.cho_solve(sl.cho_factor(G), X.T)
            except Exception: M1 += X @ np.linalg.pinv(G, hermitian=True) @ X.T; o['patch_chol_bad'] = o.get('patch_chol_bad', 0) + 1
    L = np.vstack(Lrows); kinds = np.array([t[0] for t in tag]); lams = np.array([t[2] for t in tag])
    o.update(nsel=int((kinds == 's').sum()), nsmall=int((kinds == 'z').sum()), sel_tile=[i['sel'] for i in info], w_tile=[i['w'] for i in info], inf_tile=int(sum(i['inf'] for i in info)), hnull=int(sum(i['hnull'] for i in info)), lam_next=max((i.get('lam_next') or 0. for i in info)), gap_tile=[min((g[0] for g in gt if g[0] is not None), default=None), max((g[1] for g in gt if g[1] is not None), default=None)], patch_sz=[len(p) for p in patches])
    # colours of the patches by leaves (energy overlap): greedy bound and the largest number of patches on one leaf
    onleaf = np.zeros(nl, int)
    for Oi in patches: onleaf[sorted({c for u in Oi for c in lof[u]})] += 1
    o.update(max_on_leaf=int(onleaf.max()), tset=round(time.time() - t0))
    try: Lc = np.linalg.cholesky(A)
    except np.linalg.LinAlgError: o['error'] = 'energy not positive definite on the kernel'; open(out, 'a').write(json.dumps(o) + '\n'); return o
    wA = np.linalg.eigvalsh(A); o.update(A_lo=float(wA[0]), A_hi=float(wA[-1])); Ai = sl.cho_solve((Lc, True), np.eye(m)); LZ = L @ Zg
    def build(rows):
        Q, R, piv = sl.qr(LZ[rows].T, mode='economic', pivoting=True); dg = abs(np.diag(R)); r = int((dg > 1e-10 * dg[0]).sum()); Qr = Q[:, :r]; C = Ai @ Qr; Ei = np.linalg.inv(Qr.T @ C); CE = C @ Ei; Q0 = CE @ C.T; Pi = np.eye(m) - CE @ (C.T @ A)
        return r, Q0, Pi, (float(dg[r - 1] / dg[0]), float(dg[r] / dg[0]) if r < len(dg) else 0.)
    def spec(M, vec=False):
        S = Lc.T @ ((M + M.T) / 2) @ Lc
        if vec: w, V = np.linalg.eigh(S); return w, sl.solve_triangular(Lc.T, V[:, [0, -1]], lower=False)
        return np.linalg.eigvalsh(S), None
    allr = np.arange(len(L)); r, Q0, Pi, gq = build(allr); M = Q0 + Pi @ M1 @ Pi.T; w, V = spec(M, not big); N = steps(1 / tau, 4.)
    o.update(coarse=r, frac=r / m, gap_coarse=gq, lo=float(w[0]), hi=float(w[-1]), low3=w[:3].tolist(), N=N, exact=steps(w[0], w[-1]) if w[0] > 0 else None)
    wa, _ = spec(Q0 + M1); o.update(add_lo=float(wa[0]), add_hi=float(wa[-1]))
    if not big:
        rng = np.random.default_rng(seed); xr = rng.standard_normal(m); xr = M @ (A @ xr)
        for nm, xs in (('slow', V[:, 0]), ('top', V[:, 1]), ('mix', xr), ('sum', V[:, 0] / np.sqrt(V[:, 0] @ A @ V[:, 0]) + V[:, 1] / np.sqrt(V[:, 1] @ A @ V[:, 1]) + xr / np.sqrt(xr @ A @ xr))): o['cheb_' + nm] = cheb(A, M, 1 / tau, 4., N, xs)
        o['cheb_add'] = cheb(A, Q0 + M1, 1 / tau, 5., steps(1 / tau, 5.), xr)
    if ctl:
        s_ = np.flatnonzero(kinds == 's')
        if len(s_):
            k = s_[np.argmax(lams[s_])]; r1, Q1, P1, _ = build(np.delete(allr, k)); w1, _ = spec(Q1 + P1 @ M1 @ P1.T); o.update(ctl_one_lo=float(w1[0]), ctl_one_lam=float(lams[k]), ctl_one_r=r1)
            k = s_[np.argmin(lams[s_])]; r1, Q1, P1, _ = build(np.delete(allr, k)); w1, _ = spec(Q1 + P1 @ M1 @ P1.T); o.update(ctl_least_lo=float(w1[0]), ctl_least_lam=float(lams[k]))
        r1, Q1, P1, _ = build(np.flatnonzero(kinds != 's')); w1, _ = spec(Q1 + P1 @ M1 @ P1.T); o.update(ctl_none_lo=float(w1[0]), ctl_none_r=r1)
    if ctl2:   # which selected functions carry the bound: without those over 100, without those up to 100, without one whole tile's; and the count on [1 / tau, 3]
        tg = np.array([t[1] for t in tag]); sk = kinds == 's'
        for nm, drop in (('big', sk & (lams > 100)), ('mod', sk & (lams <= 100)), ('tile', sk & (tg == np.bincount(tg[sk]).argmax() if sk.any() else sk))):
            r1, Q1, P1, _ = build(np.flatnonzero(~drop)); w1, _ = spec(Q1 + P1 @ M1 @ P1.T); o['c2_' + nm] = (int(drop.sum()), float(w1[0]), float(w1[-1]))
        if not big: N3 = steps(1 / tau, 3.); o['N3'] = N3; o['cheb3'] = [cheb(A, M, 1 / tau, 3., N3, xs)[0] for xs in (V[:, 0], V[:, 1], xr)]
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o) + '\n')
    print(f"{cid} {pose} H{H} ox{ox} oy{oy} tau{tau} mass{mass}: m {m} tiles {nt} minwid {o['minwid']} coarse {r} ({100 * r / m:.1f} %: c {len(corner)} f {nflux} s {o['nsel']} z {o['nsmall']}) lo {w[0]:.4f} hi {w[-1]:.4f} add [{wa[0]:.3f}, {wa[-1]:.3f}] cheb {o.get('cheb_slow')} {o.get('cheb_mix')} ctl one {o.get('ctl_one_lo')} none {o.get('ctl_none_lo')} maxleaf {o['max_on_leaf']} | gaps B {gapB} put {o['gap_put']} flux {o['gap_flux']} tile {o['gap_tile']} res {resid:.1e} | {o['sec']} s", flush=True)
    return o
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k == 'pb' else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E)[:300], **kw)) + '\n')
