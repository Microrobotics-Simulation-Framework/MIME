"""join_c.py (a changed copy of join_b.py: the reference keeps Schur values down to 1e-14 of the top and records the lowest raw ones; a chain of over 400 planned loops is not run, only counted) out.jsonl case pose.. key=val..: spectral selection of a coarse space for A_r = K + r B'B on the 2-D rig's matrices.
Two forms. V: all unknowns, patch = a closed block of leaves, pointwise weights. S: block interiors eliminated, patch = a block's
shared unknowns, pieces = the blocks' own Schur complements. Selection (D A_i D) w = lam N_i w, keep lam > tau.
keys: tau, Hc (block leaves), rs (list of r, comma), y1 (1: bottom block row = the lowest leaf row alone), sb (1: rows of B at unit norm),
exV (1: dense spectrum of form V), chain (1: multiplier loop against a direct solve), modes (tau,none,plant), nn (1: Neumann form too)"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import rigsys

def edges(lo, hi, H):
    k = max(1, round((hi - lo) / H)); return [lo + round(i * (hi - lo) / k) for i in range(k + 1)]
def nsteps(lo, hi, tol=1e-8):
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1)))) if c > 1 + 1e-12 else 1

class Sys:
    """leaf pieces and the block layout; nothing here depends on r"""
    def __init__(s, q, Hc=6, y1=0, sb=1):
        s.q = q; s.n = n = q.n; B = q.B.tocsr(); nl = len(q.lf); assert B.shape[0] == 3 * nl
        nrm = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); s.Bn = (sp.diags(1 / nrm) @ B).tocsr() if sb else B; s.rown = (float(nrm.min()), float(nrm.max()))
        s.leaf = []
        for c, l in enumerate(q.lf):
            d = np.asarray(l['dof']); Bc = s.Bn[3 * c:3 * c + 3].toarray(); msk = np.ones(n, bool); msk[d] = False; assert not Bc[:, msk].any(), 'a row reads outside its leaf'
            s.leaf.append((d, np.asarray(l['Ke']), Bc[:, d]))
        ij = np.array([l['ij'] for l in q.lf]); lo = ij.min(0); hi = ij.max(0) + 1; ex = edges(lo[0], hi[0], Hc); ey = edges(lo[1], hi[1], Hc) if not y1 else [lo[1]] + edges(lo[1] + y1, hi[1], Hc)
        a = np.searchsorted(ex, ij[:, 0], 'right') - 1; b = np.searchsorted(ey, ij[:, 1], 'right') - 1; key = {}
        for c in range(nl): key.setdefault((int(a[c]), int(b[c])), []).append(c)
        s.blocks = []; s.mult = np.zeros(n, int)
        for (a_, b_), cs in sorted(key.items()):
            S = np.unique(np.concatenate([s.leaf[c][0] for c in cs])); s.mult[S] += 1; s.blocks.append(dict(ab=(a_, b_), leaves=cs, S=S))
        assert s.mult.min() >= 1
        s.G = np.flatnonzero(s.mult > 1); s.gid = np.full(n, -1); s.gid[s.G] = np.arange(len(s.G))
    def build(s, r, dense=False):
        """A_r as a sum of leaf pieces; every block's own matrix, its interior factor, its Schur complement on the shared unknowns"""
        n = s.n; R, C, V = [], [], []; loc = np.full(n, -1)
        for bl in s.blocks:
            S = bl['S']; loc[S] = np.arange(len(S)); N = np.zeros((len(S), len(S)))
            for c in bl['leaves']:
                d, Ke, Bc = s.leaf[c]; E = Ke + r * (Bc.T @ Bc); N[np.ix_(loc[d], loc[d])] += E
            N = (N + N.T) / 2; bl['N'] = N; i, j = np.nonzero(N); R.append(S[i]); C.append(S[j]); V.append(N[i, j])
            I = np.flatnonzero(s.mult[S] == 1); g = np.flatnonzero(s.mult[S] > 1); bl['I'] = I; bl['g'] = g
            if len(I): cf = sl.cho_factor(N[np.ix_(I, I)]); X = sl.cho_solve(cf, N[np.ix_(I, g)]); Sc = N[np.ix_(g, g)] - N[np.ix_(g, I)] @ X
            else: cf = None; X = np.zeros((0, len(g))); Sc = N[np.ix_(g, g)]
            bl.update(cf=cf, X=X, Sc=(Sc + Sc.T) / 2)
        s.A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n, n)); s.Ad = s.A.toarray() if dense else None
        m = len(s.G); s.Sg = np.zeros((m, m))
        for bl in s.blocks: k = s.gid[bl['S'][bl['g']]]; s.Sg[np.ix_(k, k)] += bl['Sc']
    def patches(s, form):
        out = []
        for bl in s.blocks:
            if form == 'V': S = bl['S']; D = 1. / s.mult[S]; Ai = s.A[S][:, S].toarray(); N = bl['N']; idx = S
            else:
                if not len(bl['g']): continue
                S = bl['S'][bl['g']]; idx = s.gid[S]; D = 1. / s.mult[S]; Ai = s.Sg[np.ix_(idx, idx)]; N = bl['Sc']
            Ai = (Ai + Ai.T) / 2; DAD = D[:, None] * Ai * D; p = dict(idx=idx, D=D, Ai=Ai, N=N, DAD=DAD, ab=bl['ab'])
            try: th, W = sl.eigh(DAD, N + DAD); p.update(th=th, W=W, fail=None)
            except Exception as E: p.update(th=np.zeros(0), W=np.zeros((len(idx), 0)), fail=repr(E)[:80])
            out.append(p)
        return out

def pick(P, m, tau, mode='tau', plant=1.):
    """coarse columns; and each patch's own re-check: the largest lam on the complement of what it kept"""
    cols = []; info = []
    for p in P:
        th = p['th']; lam = th / np.maximum(1 - th, 1e-300) * plant; kp = np.flatnonzero(lam > tau) if mode != 'none' else np.zeros(0, int)
        C = np.zeros((m, len(kp))); C[p['idx']] = p['D'][:, None] * p['W'][:, kp]; cols.append(C); chk = None
        if p['fail'] is None and len(p['idx']) > len(kp):
            Bm = p['N'] + p['DAD']; Y = sl.null_space((Bm @ p['W'][:, kp]).T) if len(kp) else np.eye(len(p['idx']))
            t2 = sl.eigh(Y.T @ p['DAD'] @ Y, Y.T @ Bm @ Y, eigvals_only=True)[-1]; chk = float(t2 / max(1 - t2, 1e-300))
        info.append(dict(n=len(p['idx']), kept=len(kp), inf=int((th > 1 - 1e-9).sum()), big=int((lam > 1e3 * tau).sum()), recheck=chk, fail=p['fail']))
    return (np.concatenate(cols, 1) if cols else np.zeros((m, 0))), info

def precond(A, P, C, nn=False):
    """Q + (1 - QA) M1 (1 - AQ): exact coarse solve, exact patch solves (nn: weighted pseudo-inverses of the pieces instead)"""
    m = len(A); M1 = np.zeros((m, m)); bad = 0
    for p in P:
        k = p['idx']
        if nn: w, U = np.linalg.eigh(p['N']); ok = w > 1e-10 * w[-1]; Xi = (U[:, ok] / w[ok]) @ U[:, ok].T; Xi = p['D'][:, None] * Xi * p['D']
        else:
            try: Xi = sl.cho_solve(sl.cho_factor(p['Ai']), np.eye(len(k)))
            except Exception: bad += 1; Xi = np.linalg.pinv(p['Ai'], hermitian=True)
        M1[np.ix_(k, k)] += Xi
    if not C.shape[1]: return M1, 0, bad
    Qc, Rc = np.linalg.qr(C); dg = abs(np.diag(Rc)); rk = int((dg > 1e-10 * dg.max()).sum()); E = Qc.T @ A @ Qc; Ei = np.linalg.pinv((E + E.T) / 2, hermitian=True, rcond=1e-13)
    Pm = np.eye(m) - Qc @ (Ei @ (A @ Qc).T); return Qc @ Ei @ Qc.T + Pm @ M1 @ Pm.T, rk, bad

def spectrum(A, M):
    try: L = np.linalg.cholesky(A); return np.linalg.eigvalsh(L.T @ ((M + M.T) / 2) @ L), 'chol'
    except np.linalg.LinAlgError: ev = np.linalg.eigvals(M @ A); return np.sort(ev.real), 'general, imag %.1e' % abs(ev.imag).max()
def cg(A, M, tol=1e-8, seed=1, kmax=2000):
    rng = np.random.default_rng(seed); xs = rng.standard_normal(len(A)); b = A @ xs; x = np.zeros(len(A)); r = b.copy(); z = M @ r; p = z.copy(); e0 = xs @ b; rz = r @ z
    for k in range(1, kmax + 1):
        Ap = A @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap; e = x - xs
        if e @ (A @ e) <= tol ** 2 * e0: return k
        z = M @ r; rz, old = r @ z, rz; p = z + rz / old * p
    return -1
def cheb(A, M, b, lo, hi, N):
    """N steps of the fixed polynomial for A x = b on [lo, hi], zero start"""
    th = (hi + lo) / 2; de = (hi - lo) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros(len(b)); r = b.copy(); d = M @ r / th
    for k in range(N):
        x += d; r -= A @ d; rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * (M @ r); rho = rn
    return x

def chain(s, r, M, lo, hi, ref, tol=1e-8):
    """the multiplier loop with the count fixed beforehand: outer loops from r mu, inner steps of the fixed polynomial on the shared unknowns"""
    f, us, mu, ef = ref; n = s.n; Bn = s.Bn; rho = 1 / (1 + r * mu); nout = max(1, int(np.ceil(np.log(2 / tol) / np.log1p(r * mu)))); G = s.G; K = s.q.K
    planned = nout; nout = min(nout, 3) if nout > 400 else nout   # over 400 planned loops: run 3 (what a stop by the rows' residual would do) and record the plan
    def inner(res, N):
        """A_r d = res: interiors eliminated block by block, N fixed steps on the shared unknowns (N < 0: dense direct solve there)"""
        g = res[G].copy(); y = np.zeros(n)
        for bl in s.blocks:
            if bl['cf'] is None: continue
            I = bl['S'][bl['I']]; y[I] = sl.cho_solve(bl['cf'], res[I]); g[s.gid[bl['S'][bl['g']]]] -= bl['X'].T @ res[I]
        xg = cheb(s.Sg, M, g, lo, hi, N) if N >= 0 else np.linalg.solve(s.Sg, g); d = np.zeros(n); d[G] = xg
        for bl in s.blocks:
            if bl['cf'] is None: continue
            I = bl['S'][bl['I']]; d[I] = y[I] - bl['X'] @ xg[s.gid[bl['S'][bl['g']]]]
        return d
    out = {}; fn = np.linalg.norm(f)
    for var in ('asm', 'sep'):
        # asm: the residual through the assembled K + r B'B (the unchanged form); sep: K and the rows applied one after the other, so that r B'(B u) is formed from the small B u
        o2 = {}
        for name in ('exact', 'fixed'):
            u = np.zeros(n); lam = np.zeros(Bn.shape[0]); errs = []; rows = []; Ns = []; rs_ = []
            for k in range(nout + 3):
                N = -1 if name == 'exact' else nsteps(lo, hi, min(.5, tol / 4 if k == 0 else tol / 4 / rho ** (k - .5)))
                if k >= nout and name == 'fixed': N = nsteps(lo, hi, .5)
                res = f - Bn.T @ lam - s.A @ u if var == 'asm' else f - Bn.T @ lam - K @ u - r * (Bn.T @ (Bn @ u))
                rs_.append(float(np.linalg.norm(res) / fn)); u = u + inner(res, N); lam = lam + r * (Bn @ u); e = u - us; errs.append(float(np.sqrt(e @ (K @ e)) / ef)); rows.append(float(np.linalg.norm(Bn @ u))); Ns.append(N)
            o2[name] = dict(err=errs, rows=rows, N=Ns, res=rs_)
        out[var] = o2
    out.update(nout=nout, rho=rho, total=int(sum(out['sep']['fixed']['N'][:nout])), err_at_nout=out['sep']['fixed']['err'][nout - 1], exact_at_nout=out['sep']['exact']['err'][nout - 1], asm_at_nout=out['asm']['fixed']['err'][nout - 1], res_at_nout=out['sep']['fixed']['res'][nout], floor_sep=min(out['sep']['fixed']['err']), floor_asm=min(out['asm']['fixed']['err']))
    out.update(planned=planned, skipped=bool(planned > 400))
    return out

def reference(s, seed=7):
    """direct solve of K u + B'l = f, B u = 0 for a random load; mu = least non-zero value of B K^-1 B'"""
    K = s.q.K.toarray(); cf = sl.cho_factor(K); Bd = s.Bn.toarray(); KB = sl.cho_solve(cf, Bd.T); Sb = Bd @ KB; Sb = (Sb + Sb.T) / 2; w, U = np.linalg.eigh(Sb); ok = w > 1e-14 * w[-1]
    f = np.random.default_rng(seed).standard_normal(s.n); uf = sl.cho_solve(cf, f); l = (U[:, ok] / w[ok]) @ (U[:, ok].T @ (Bd @ uf)); us = uf - KB @ l
    return (f, us, float(w[ok][0]), float(np.sqrt(f @ uf))), dict(mu=float(w[ok][0]), mu_top=float(w[-1]), nullB=int((~ok).sum()), mu5=w[ok][:5].tolist(), raw6=w[:6].tolist(), ref_rows=float(np.linalg.norm(Bd @ us)), ustar=float(np.sqrt(us @ (s.q.K @ us)) / np.sqrt(f @ uf)))

def make(cid, pose):
    """wall:<s>: a wall across the box (a stadium of half thickness 1.5 from the bottom to the top), open by s at the bottom and at the top; other cases as the rig makes them"""
    if cid.startswith('wall:'):
        import drv, boxq, bench_cases as bc
        w = float(cid.split(':')[1]); c, _, _ = drv.case_of('disc:1', 1., 8., 'none'); case = dict(c, bodies=[bc.stadium(12 - w - 1.5, 1.5, (0., 12.), np.pi / 2)])
        p = boxq.BP(case, 1., drv.pose_of(pose, case, 1.), lambda p_, X, hp: np.zeros(len(X), bool), 0, 1e-4, 10); p.assemble('BKS'); return p
    return rigsys.make(cid, pose, 0, 1e-4, 10, 'none')

def go(out, cid, pose, tau=2., Hc=6, rs='0,1,1e2,1e4,1e6,1e8', y1=0, sb=1, exV=0, chain_=0, modes='tau,none,plant', nn=0, forms='V,S', tol=1e-8):
    t0 = time.time(); p = make(cid, pose); q = rigsys.RigSys(p); s = Sys(q, int(Hc), int(y1), int(sb)); n = s.n; mG = len(s.G)
    o = dict(case=cid, pose=pose, tau=tau, Hc=int(Hc), y1=int(y1), sb=int(sb), n=n, rows=int(s.Bn.shape[0]), nG=mG, nblock=len(s.blocks), tiny=float(p.pc.min()), rown=s.rown, psz=[len(b['S']) for b in s.blocks], multmax=int(s.mult.max()), runs=[])
    ref = None
    if chain_: ref, rd = reference(s); o.update(rd)
    for r in [float(x) for x in str(rs).split(',')]:
        s.build(r, dense=bool(exV)); rec = dict(r=r)
        for form in forms.split(','):
            P = s.patches(form); A = s.Ad if form == 'V' else s.Sg; m = n if form == 'V' else mG; kc = 4 if form == 'V' else 9; lo_p = 1 / max(1., tau); fr = dict(kc=kc, lo_proved=lo_p, N_proved=nsteps(lo_p, kc, tol), eigfail=sum(pp['fail'] is not None for pp in P), fac=int(sum(len(pp['idx']) ** 2 for pp in P)), intfac=int(sum(len(b['I']) ** 2 for b in s.blocks)))
            dense = form == 'S' or exV
            for md in modes.split(','):
                C, info = pick(P, m, tau, 'none' if md == 'none' else 'tau', 0.9 if md == 'plant' else 1.); g = dict(D=int(C.shape[1]), frac_n=C.shape[1] / n, frac_m=C.shape[1] / m, per=[i['kept'] for i in info], inf=int(sum(i['inf'] for i in info)), big=int(sum(i['big'] for i in info)), recheck_max=max([i['recheck'] for i in info if i['recheck'] is not None], default=None), flagged=sum(1 for i in info if i['recheck'] is not None and i['recheck'] > tau * (1 + 1e-9)), colnnz=int((C != 0).sum()))
                if md == 'plant': g['changed'] = sum(1 for a, b in zip(g['per'], fr['tau']['per']) if a != b)
                if dense:
                    try:
                        M, rk, bad = precond(A, P, C); w, how = spectrum(A, M); g.update(rank=rk, bad=bad, how=how, lo=float(w[0]), hi=float(w[-1]), cg=cg(A, M))
                        if md == 'tau':
                            rng = np.random.default_rng(3); xs = rng.standard_normal(m); b = A @ xs; x = cheb(A, M, b, lo_p, kc, fr['N_proved']); e = x - xs; g['cheb'] = float(np.sqrt(e @ (A @ e) / (xs @ b)))
                            if nn and form == 'S': M2, _, _ = precond(A, P, C, nn=True); w2, h2 = spectrum(A, M2); g.update(nn_lo=float(w2[0]), nn_hi=float(w2[-1]), nn_cg=cg(A, M2))
                            if chain_ and form == 'S' and r > 0: g['chain'] = chain(s, r, M, lo_p, kc, ref, tol)
                    except Exception as E: g['error'] = repr(E)[:160]
                fr[md] = g; print(f"{cid} {pose} r {r:g} {form} {md}: D {g['D']} ({100 * g['frac_n']:.1f} % of n, {100 * g['frac_m']:.1f} % of its space) inf {g['inf']} big {g['big']} recheck {g['recheck_max']} flagged {g['flagged']} | lo {g.get('lo')} hi {g.get('hi')} cg {g.get('cg')} cheb {g.get('cheb')} proved [{lo_p}, {kc}] N {fr['N_proved']} {g.get('error', '')}", flush=True)
                if 'chain' in g: ch = g['chain']; print('   chain: planned', ch['planned'], 'run', ch['nout'], 'total', ch['total'], 'err sep', ch['err_at_nout'], 'asm', ch['asm_at_nout'], 'res', ch['res_at_nout'], 'floors', ch['floor_sep'], ch['floor_asm'], flush=True)
            rec[form] = fr
        o['runs'].append(rec)
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); return o

if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); k = 'chain_' if k == 'chain' else k; kw[k] = v if k in ('modes', 'rs', 'forms') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E), **{k: str(v) for k, v in kw.items()})) + '\n')
