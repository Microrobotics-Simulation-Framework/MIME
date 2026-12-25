"""sel.py out.jsonl case pose [key=val ...]: spectral selection of a coarse space on the rig's own matrices, in kernel coordinates built here.
keys: tau, Hc (core leaves), d (ramp leaves), ex (1: dense spectrum checks), nl (body patch layers), sc (1: unit diagonal)"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
import rigsys

def kernel(q):
    """Z (n x m): stream values at wet vertices, one value a body, free unknowns -> all unknowns, rows met"""
    n = q.n; vid = {k: i for i, k in enumerate(sorted(q.vert))}; nv = len(vid)
    bod = sorted({e[x] for e in q.seg for x in 'AB' if e[x][0] == 'b'}); bid = {b: nv + i for i, b in enumerate(bod)}; nb = len(bod)
    mids = np.array([e['mid'] for e in q.seg]); bubs = np.array([u for b in q.bub for u in b]); dep = np.zeros(n, bool); dep[mids] = True; assert not dep[bubs].any(); dep[bubs] = True
    assert len(set(mids)) == len(mids) and len(set(bubs)) == len(bubs)
    free = np.flatnonzero(~dep); fid = np.full(n, -1); fid[free] = nv + nb + np.arange(len(free)); m = nv + nb + len(free)
    r, c, v = list(free), list(fid[free]), [1.] * len(free)
    def col(e):
        return None if e == 'wall' else (bid[e] if e[0] == 'b' else vid[tuple(int(x) for x in e[1:])])
    for e in q.seg:
        k, vs = e['F']; j = int(np.flatnonzero(k == e['mid'])[0]); dg = vs[j]; assert dg > 0
        for x, sg in zip('AB', e['sgn']):
            cc = col(e[x])
            if cc is not None: r.append(e['mid']); c.append(cc); v.append(sg / dg)
        for kk, vv in zip(k, vs):
            if kk == e['mid']: continue
            assert not dep[kk], 'a face flux reads another dependent unknown'
            r.append(e['mid']); c.append(fid[kk]); v.append(-vv / dg)
    Z1 = sp.csr_matrix((v, (r, c)), (n, m)); B = q.B.tocsr(); isb = np.zeros(n, bool); isb[bubs] = True; rows = []; piv = []
    r, c, v = [], [], []
    for p, (b0, b1) in enumerate(q.bub):
        Bm = B[[3 * p + 1, 3 * p + 2]].toarray(); M = Bm[:, [b0, b1]]; o = np.flatnonzero(abs(Bm).sum(0) > 0); o = o[~isb[o]]; assert abs(Bm[:, isb]).sum() == abs(M).sum(), 'moment rows read another leaf own'
        X = -np.linalg.solve(M, Bm[:, o]); piv.append(abs(np.linalg.det(M)) / np.prod(np.linalg.norm(Bm, axis=1)))
        for a, bb in enumerate((b0, b1)): r += [bb] * len(o); c += list(o); v += list(X[a])
    T = sp.csr_matrix((v, (r, c)), (n, n)); Z = (Z1 + T @ Z1).tocsr()
    pos = np.full((m, 2), np.nan)
    for k, i in vid.items(): pos[i] = (2 * k[0], 2 * k[1])
    for u in free: pos[fid[u]] = q.pos[u]
    return Z, nv, nb, pos, float(min(piv))

def ramp(x, a, b, d, lo, hi):
    """1-D weight of the chunk [a, b] (leaf lines), ramps of d leaves about a and b, none at the ends lo, hi; x in leaves"""
    w = np.ones_like(x)
    if a > lo: w = np.minimum(w, np.clip((x - (a - d)) / (2 * d), 0, 1))
    if b < hi: w = np.minimum(w, np.clip(((b + d) - x) / (2 * d), 0, 1))
    return w
def chunks(lo, hi, H):
    k = max(1, round((hi - lo) / H)); e = [lo + round(i * (hi - lo) / k) for i in range(k + 1)]; return list(zip(e[:-1], e[1:]))

class Sel:
    def __init__(s, q, Hc=6, d=1., nl=1, sc=1, y1=0):
        t = time.time(); s.q = q; Z, s.nv, s.nb, pos, s.mpiv = kernel(q); s.m = m = Z.shape[1]; B = q.B.tocsr()
        nrm = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); BZ = sp.diags(1 / nrm) @ B @ Z; s.rows = float(abs(BZ).max()) if BZ.nnz else 0.
        s.zmax = float(abs(Z).max()); A = (Z.T @ q.K @ Z).tocsr(); dA = A.diagonal(); s.dA = (float(dA.min()), float(dA.max()))
        s.sc = 1 / np.sqrt(dA) if sc else np.ones(m); Z = (Z @ sp.diags(s.sc)).tocsr(); s.Z = Z; s.A = (Z.T @ q.K @ Z).toarray(); s.A = (s.A + s.A.T) / 2
        # leaf squares in coordinates
        s.sq = []; s.sup = [set() for _ in range(m)]
        for c, l in enumerate(q.lf):
            G = l['R'] @ Z[l['dof']].toarray(); k = np.flatnonzero(abs(G).sum(0) > 0); s.sq.append((k, G[:, k]))
            for u in k: s.sup[u].add(c)
        ij = np.array([l['ij'] for l in q.lf]); s.ij = ij; x = pos / 2
        # body patches: layers of leaves about the leaves that read the body's value
        bw = []; s.patch = []; g_all = np.zeros(m)
        for b in range(s.nb):
            cb = s.nv + b; lay = {c: 1 for c in range(len(q.lf)) if cb in set(s.sq[c][0])}
            for L in range(2, nl + 1):
                near = {c for u in {u for c in lay for u in s.sq[c][0] if u != cb} for c in s.sup[u]} - set(lay)
                for c in near: lay[c] = L
            f = lambda c: max(0., 1 - (lay[c] - 1) / nl) if c in lay else 0.
            g = np.array([np.mean([f(c) for c in s.sup[u]]) if s.sup[u] else 0. for u in range(m)]); g[cb] = 1.; bw.append(g); g_all += g
        assert g_all.max() <= 1 + 1e-12, 'two bodies share a leaf: not handled'
        lo = ij.min(0); hi = ij.max(0) + 1; s.cx = chunks(lo[0], hi[0], Hc); s.cy = chunks(lo[1], hi[1], Hc) if not y1 else [(lo[1], lo[1] + y1)] + chunks(lo[1] + y1, hi[1], Hc); reg = ~np.isnan(x[:, 0]); col = 0
        for g in bw: s.patch.append(dict(kind='body', w=g, col=4))
        for a, (x0, x1) in enumerate(s.cx):
            for b_, (y0, y1) in enumerate(s.cy):
                w = np.zeros(m); w[reg] = ramp(x[reg, 0], x0, x1, d, lo[0], hi[0]) * ramp(x[reg, 1], y0, y1, d, lo[1], hi[1]) * (1 - g_all[reg]); s.patch.append(dict(kind='reg', w=w, col=(a % 2) * 2 + b_ % 2, box=(x0, x1, y0, y1)))
        W = sum(p['w'] for p in s.patch); s.pou = float(abs(W - 1).max()); s.k0 = np.zeros(len(q.lf), int)
        for p in s.patch:
            S = np.flatnonzero(p['w'] > 0); p['S'] = S; ins = np.zeros(m, bool); ins[S] = True; loc = np.full(m, -1); loc[S] = np.arange(len(S)); N = np.zeros((len(S), len(S))); nin = 0
            for c in {c for u in S for c in s.sup[u]}:
                k, G = s.sq[c]
                if ins[k].all(): N[np.ix_(loc[k], loc[k])] += G.T @ G; nin += 1; s.k0[c] += 1
            D = p['w'][S]; Ai = s.A[np.ix_(S, S)]; DAD = D[:, None] * Ai * D; p.update(N=N, D=D, Ai=Ai, DAD=DAD, nin=nin)
            try:
                th, V = sl.eigh(DAD, N + DAD); p['th'] = th; p['V'] = V; p['fail'] = None
            except Exception as E: p['fail'] = repr(E)[:80]; p['th'] = np.zeros(0); p['V'] = np.zeros((len(S), 0))
        s.tsetup = time.time() - t
    def pick(s, tau=2., mode='tau', plant=1.):
        """columns of the coarse space; mode tau: lam > tau; fix<k>: k largest a patch; none"""
        cols = []; info = []
        for p in s.patch:
            th = p['th']; lam = th / np.maximum(1 - th, 1e-300) * plant
            if mode == 'tau': kp = np.flatnonzero(lam > tau)
            elif mode == 'none': kp = np.zeros(0, int)
            else: kp = np.argsort(-th)[:int(mode[3:])]
            C = np.zeros((s.m, len(kp))); C[p['S']] = p['D'][:, None] * p['V'][:, kp]; cols.append(C)
            # the patch's own re-check: largest lam on the complement of the kept (orthogonal in N + DAD), by a fresh eigenproblem
            chk = None
            if p['fail'] is None and len(p['S']) > len(kp):
                Bm = p['N'] + p['DAD']; Vk = p['V'][:, kp]; Y = sl.null_space((Bm @ Vk).T) if len(kp) else np.eye(len(p['S']))
                t2 = sl.eigh(Y.T @ p['DAD'] @ Y, Y.T @ Bm @ Y, eigvals_only=True)[-1]; chk = float(t2 / max(1 - t2, 1e-300))
            info.append(dict(kind=p['kind'], box=p.get('box'), n=len(p['S']), nin=p['nin'], kept=len(kp), inf=int((th > 1 - 1e-9).sum()), recheck=chk, fail=p['fail'], nxt=float(np.sort(lam)[-len(kp) - 1]) if len(kp) < len(lam) else None))
        return (np.concatenate(cols, 1) if cols else np.zeros((s.m, 0))), info
    def M1(s):
        M = np.zeros((s.m, s.m)); bad = 0
        for p in s.patch:
            S = p['S']
            try: M[np.ix_(S, S)] += sl.cho_solve(sl.cho_factor(p['Ai']), np.eye(len(S)))
            except Exception: bad += 1; M[np.ix_(S, S)] += np.linalg.pinv(p['Ai'])
        return M, bad
    def spec(s, C, M1):
        """eigenvalues of (Q + (1 - QA) M1 (1 - AQ)) A on the A-complement of the coarse space"""
        A = s.A; m = s.m
        if C.shape[1]:
            Cn = C / np.linalg.norm(C, axis=0); sv = np.linalg.svd(Cn, compute_uv=False); s.sv = (float(sv[0]), [float(v) for v in sv[-12:]]); Qc, Rc = np.linalg.qr(C); rk = int((abs(np.diag(Rc)) > 1e-10 * abs(np.diag(Rc)).max()).sum()); E = Qc.T @ A @ Qc; Ei = np.linalg.pinv((E + E.T) / 2, hermitian=True, rcond=1e-13); AQ = A @ Qc; Pm = np.eye(m) - Qc @ (Ei @ AQ.T)   # 1 - QA
            M = Qc @ Ei @ Qc.T + Pm @ M1 @ Pm.T
        else: M = M1; rk = 0
        try: L = np.linalg.cholesky(A); w = np.linalg.eigvalsh(L.T @ ((M + M.T) / 2) @ L); s.how = 'chol'
        except np.linalg.LinAlgError: ev = np.linalg.eigvals(M @ A); w = np.sort(ev.real); s.how = 'general, largest imaginary part %.1e' % abs(ev.imag).max()
        return w, M, rk

def steps(lo, hi, tol=1e-8):
    c = hi / lo; return int(np.ceil(np.arccosh(1 / tol) / np.arccosh((c + 1) / (c - 1)))) if c > 1 + 1e-12 else 1
def cg(A, M, tol=1e-8, seed=1, kmax=3000):
    rng = np.random.default_rng(seed); xs = M @ (A @ rng.standard_normal(len(A))); b = A @ xs; x = np.zeros(len(A)); r = b.copy(); z = M @ r; p = z.copy(); e0 = xs @ b; rz = r @ z
    for k in range(1, kmax + 1):
        Ap = A @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap; e = x - xs
        if e @ (A @ e) <= tol ** 2 * e0: return k
        z = M @ r; rz, old = r @ z, rz; p = z + rz / old * p
    return -1

def cheb(A, M, a, b, N, seed=1, more=(1, 3, 10)):
    """fixed Chebyshev on [a, b], zero start: energy error over the answer's energy after N, 3N, 10N steps"""
    rng = np.random.default_rng(seed); xs = M @ (A @ rng.standard_normal(len(A))); f = A @ xs; e0 = xs @ f; th = (b + a) / 2; de = (b - a) / 2; s1 = th / de; rho = 1 / s1; x = np.zeros(len(A)); r = f.copy(); d = M @ r / th; out = []
    for k in range(1, max(more) * N + 1):
        x += d; r -= A @ d; rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * (M @ r); rho = rn
        if k in [j * N for j in more]: e = x - xs; out.append(float(np.sqrt(e @ (A @ e) / e0)))
    return out
def go(out, cid, pose, tau=2., Hc=6, d=1., ex=1, nl=1, sc=1, modes='tau,none,fix4,plant', y1=0, stiff=0., where='far', ko=0):
    t0 = time.time(); p = rigsys.make(cid, pose, 0, 1e-4, 10, 'none'); st = None
    if stiff:   # one leaf's energy multiplied: a full leaf far from the body, or the leaf nearest the throat
        i = np.array([p.g.W(b[[0, 2]] / 2 + b[[1, 3]] / 2) for b in p.bx]); full = p.pc > 1 - 1e-9; dd = np.hypot(*(i - (np.array([10., 12.]) if where == 'far' else np.array([1.5, .6]))).T); dd[~full & (where == 'far')] = 1e9; st = (int(dd.argmin()), stiff)
    q = rigsys.RigSys(p, st); s = Sel(q, int(Hc), d, int(nl), int(sc), int(y1))
    o = dict(case=cid, pose=pose, y1=int(y1), stiff=stiff, where=where, cy=s.cy, tau_=tau, Hc=int(Hc), d=d, nl=int(nl), sc=int(sc), n=q.n, m=s.m, count_ok=bool(s.m == q.n - q.B.shape[0] + 1), nv=s.nv, nb=s.nb, rows=s.rows, zmax=s.zmax, dA=s.dA, mpiv=s.mpiv, pou=s.pou, k0=int(s.k0.max()), k0min=int(s.k0.min()), npatch=len(s.patch), tiny=float(p.pc.min()), eigfail=sum(pp['fail'] is not None for pp in s.patch), psz=[len(pp['S']) for pp in s.patch], tset=round(time.time() - t0))
    kc = 4 + s.nb; lo_p = 1 / max(1., tau * o['k0']); o.update(kc=kc, lo_proved=lo_p, N_proved=steps(lo_p, kc))
    if ex:
        wA = np.linalg.eigvalsh(s.A); o.update(A_lo=float(wA[0]), A_hi=float(wA[-1]))
        if ko:   # the same energy in orthonormal coordinates of the same space: the problem's own conditioning (K at unit diagonal)
            Qz = np.linalg.qr(s.Z.toarray())[0]; wK = np.linalg.eigvalsh(Qz.T @ (q.K @ Qz)); o.update(Ko_lo=float(wK[0]), Ko_hi=float(wK[-1]), Ko_rows=float(abs(q.B @ Qz).max())); del Qz
        M1, bad = s.M1(); o['patch_chol_bad'] = bad
    for md in modes.split(','):
        C, info = s.pick(tau, 'tau' if md == 'plant' else md, 0.9 if md == 'plant' else 1.); r = dict(D=int(C.shape[1]), frac=C.shape[1] / s.m, per=[i['kept'] for i in info], inf=[i['inf'] for i in info], recheck_max=max([i['recheck'] for i in info if i['recheck'] is not None], default=None), flagged=sum(1 for i in info if i['recheck'] is not None and i['recheck'] > tau * (1 + 1e-9)), nxt=[i['nxt'] for i in info], rechk=[i['recheck'] for i in info])
        if md == 'tau': o['boxes'] = [i['box'] for i in info]; o['nin'] = [i['nin'] for i in info]
        if ex:
            try:
                w, M, rk = s.spec(C, M1); pos_ = w[w > 1e-9 * w[-1]]; nz = int((w <= 1e-9 * w[-1]).sum()); r.update(rank=rk, how=s.how, sv=getattr(s, 'sv', None), lo=float(w[0]), hi=float(w[-1]), low5=w[:5].tolist(), exact=steps(max(w[0], 1e-300), w[-1]) if w[0] > 0 else None, cg=cg(s.A, M))
                if md in ('tau', 'plant'): r['cheb'] = cheb(s.A, M, lo_p, kc, o['N_proved'])
            except Exception as E: r['error'] = repr(E)[:120]
        o[md] = r; g = r.get; print(f"{cid} {pose} {md}: m {s.m} D {r['D']} ({100 * r['frac']:.1f} %) max a patch {max(r['per'])} recheck {g('recheck_max')} flagged {r['flagged']} | lo {g('lo')} hi {g('hi')} cg {g('cg')} proved [{lo_p}, {kc}] N {o['N_proved']} | rows {s.rows:.1e} A {o.get('A_lo')}", flush=True)
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); return o
if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[3:]:
        if '=' in a: k, v = a.split('='); kw[k] = v if k in ('modes', 'where') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], sys.argv[2], a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=sys.argv[2], pose=a, error=repr(E), **kw)) + '\n')
