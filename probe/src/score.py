"""score.py out.jsonl mode load spec ...: the scorer's driver. The scored code (bound.py, cases.py and what they import) is an unchanged copy.
mode: run (one record a run), ctl (run plus sharp control, planted faults, odd vectors), cmp (this truth and control against own.py's), hang (hanging faces), scan (line case)
spec: kind,key=val,...  pose=s5 is draw 5 of the seed; ox:oy:angle is taken as written. m=K limits the steps of the rows' loop"""
import sys, json, time, hashlib, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import cases, bound
from bound import Bound
LD = np.longdouble; SEED = 90417
_r = np.random.default_rng(SEED); POSES = [(float(_r.random()), float(_r.random()), float(_r.random() * np.pi / 2)) for _ in range(24)]
class Ell:
    """products in long double; rows padded to equal length (a layout of its own)"""
    def __init__(s, A):
        A = sp.csr_matrix(A); k = np.diff(A.indptr); s.m = A.shape[0]; s.g = []
        for q in np.unique(np.ceil(np.log2(np.maximum(k, 1))).astype(int)):
            i = np.flatnonzero((k > 0) & (np.ceil(np.log2(np.maximum(k, 1))).astype(int) == q)); 
            if not len(i): continue
            L = int(k[i].max()); J = np.zeros((len(i), L), int); V = np.zeros((len(i), L), LD)
            for a, r in enumerate(i): z = slice(A.indptr[r], A.indptr[r + 1]); J[a, :k[r]] = A.indices[z]; V[a, :k[r]] = A.data[z]
            s.g.append((i, J, V[:, :, None]))
    def __matmul__(s, x):
        x = np.asarray(x, LD); y = np.zeros((s.m, x.shape[1]), LD)
        for i, J, V in s.g:
            for a in range(0, x.shape[1], 12): y[i, a:a + 12] = (V * x[J, a:a + 12]).sum(1)
        return y
class Truth:
    def __init__(T, S, order='COLAMD', it=7):
        T.S = S; T.R, T.Rt, T.B, T.Bt = Ell(S.Rb), Ell(S.Rb.T), Ell(S.B), Ell(S.Bk.T); n = S.n; K = (S.Rb.T @ S.Rb).tocsr(); lu = spl.splu(sp.bmat([[K, S.Bk.T], [S.Bk, None]]).tocsc(), permc_spec=order); b1, b2 = -S.f.astype(LD), S.c.astype(LD); x = np.zeros_like(b1); l = np.zeros((len(S.keep), b1.shape[1]), LD); T.corr = []
        for _ in range(it):
            r = np.vstack([b1 - T.Rt @ (T.R @ x) - T.Bt @ l, (b2 - T.B @ x)[S.keep]]); z = lu.solve(np.asarray(r, float)).astype(LD); x = x + z[:n]; l = l + z[n:]; T.corr.append(T.en(z[:n]))
        T.x = x; T.size = T.en(x); T.err = float(np.max(T.corr[-1] / T.size)); d = T.B @ x - b2; T.kept = float(np.abs(d[S.keep]).max() / np.abs(x).max()); T.drop = float(np.abs(d[S.dropped]).max() / np.abs(x).max()) if len(S.dropped) else 0.
    def en(T, e): return np.asarray(np.sqrt(((T.R @ e) ** 2).sum(0)), float)
def spec(a):
    k, *z = a.split(','); kw = {}
    for q in z:
        i, v = q.split('=')
        if i == 'pose': v = POSES[int(v[1:])] if v[0] == 's' else tuple(float(u) for u in v.split(':')) if ':' in v else v
        elif i in ('levels', 'm'): v = int(v)
        elif i not in ('which', 'where', 'body', 'loop'): v = float(v)
        kw[i] = v
    m = kw.pop('m', None); return k, kw, m
def zero(B, w):
    """E and the energy of w itself: the bound called as a black box on the error w (load and row values zero)"""
    S = B.S; f, c = S.f, S.c; S.f = np.zeros((S.n, w.shape[1])); S.c = np.zeros((3 * S.N, w.shape[1])); r = B(w); S.f, S.c = f, c; return r
def span(T, B, errs, cuts=(1e-5, 1e-7, 1e-9), cap=450):
    """least and largest E / energy over the span of errors, by orthonormalising in the energy in long double; the least and the largest direction are then given to the bound as a black box"""
    D = np.hstack(errs); D = D / T.en(D); met = D.shape[1]
    if met > cap: D = D[:, np.unique(np.linspace(0, met - 1, cap).astype(int))]
    W = np.asarray(T.R @ D, float); _, s, Vt = np.linalg.svd(W, full_matrices=False); o = dict(met=met, used=D.shape[1]); S = T.S
    for c in cuts:
        k = int((s > c * s[0]).sum()); Y = D @ (Vt[:k].T / s[:k]).astype(LD); g = np.linalg.qr(np.asarray(T.R @ Y, float), 'r'); Y = np.asarray(Y @ np.linalg.inv(g).astype(LD), LD); r, t, p = B.loads(T.Rt @ (T.R @ Y)); v, _ = B.lift(T.B @ Y); V = np.vstack([B.Q @ t, np.asarray(T.R @ v, float)]); _, w, U = np.linalg.svd(V, full_matrices=False); z = Y @ U[[-1, 0]].T.astype(LD); e = zero(B, z); q = e['E_raw'] / T.en(z); o[f'{c:g}'] = [k, float(w[-1]), float(w[0]), float(q[0]), float(q[1]), float(np.abs(g.T @ g - np.eye(k)).max())]
    return o, z
def held(b):
    """bytes an evaluation reads: three readings. a: factors (one triangle), leaf inverses, soft motions, shares, pattern; b: a and the leaf squares; c: every array the object holds, both triangles, long-double copies, the rows"""
    S = b.S; cs = lambda A: 12 * A.nnz + 4 * (A.shape[0] + 1); f = lambda z: 12 * z.f.L.nnz + 4 * (z.n + 1) + 16 * z.n; nb = S.off[-1]; a = f(b.G) + f(b.M) + 8 * sum(z.shape[1] * z.shape[0] for z in b.Z) + 8 * b.NS * nb + 16 * nb + 4 * (b.others.nnz + nb + 1); R = 8 * sum(r.size for r in S.R); x = lambda m: m.d.nbytes + m.i.nbytes + m.st.nbytes + m.ne.nbytes
    c = a + 12 * (b.G.f.U.nnz + b.M.f.U.nnz) + x(S.RX) + x(S.RTX) + x(S.BX) + x(S.BTX) + cs(S.Bk) + cs(b.scatter); K = cs(S.K); w = b.bytes(); return dict(K=K, a=a / K, b=(a + R) / K, c=c / K, builder=w['over_K'], builder_R=w['over_K_with_leaf_squares'], fill=[w['fill_rows'], w['fill_moments']], work=w['work'] / K)
src = open(bound.__file__).read(); assert src.count('f = m / z ') == 1; ALT = {'__name__': 'alt'}; exec(compile(src.replace('f = m / z ', 'f = m * z '), 'alt', 'exec'), ALT)      # the other force scaling, for comparison only
def norim(B, x): r, t, p = B.loads(B.residual(x)[1]); a = B.w * r[B.S.idx]; q = B.Q @ a; return np.sqrt((q * q).sum(0))
def go(C, B, T, tol, kmax, on, errs, alt=None, bcap=700):
    st = dict(k=[], q=[], ql=[], rel=[], relx=[], aft=[], stop=None, cert=None, void=0, nan=0, floor_before=0, floor_after=0, under=0, under_more=0, of=0, least=9e9, row=0., rem=0., sum=0., alt=[], worst=(0, None), beyond=0); keep = {}
    def w(k, x):
        e = T.en(x - T.x); st['relx'].append(float((e / T.size).max()))
        if (e > 1e-14 * T.size).all() and len(errs) < bcap: errs.append(np.asarray(x - T.x))
        if k < 3: return False
        r = B(x, tol); q = r['E_raw'] / e; st['of'] += len(q); st['under'] += int((r['E_raw'] < e).sum()); st['under_more'] += int((r['E_raw'] < e - 3 * T.err * T.size).sum()); st['void'] += int(r['void'].any()); st['nan'] += int(not np.isfinite(r['E_raw']).all()); st['sum'] = max(st['sum'], float(r['sum'].max())); st['row'] = max(st['row'], float(r['row_rel'].max())); st['rem'] = max(st['rem'], float(r['lift_rem_rel'].max()))
        if (e > 1e4 * T.err * T.size).all(): st['least'] = min(st['least'], float(q.min()))
        if st['stop'] is None:
            st['q'].append(q); st['k'].append(k); st['floor_before'] += int(r['floor'].any())
            if q.max() > st['worst'][0]: st['worst'] = (float(q.max()), k); keep['w'] = x.copy()
            if alt is not None and (k < 60 or k % 10 == 0): st['alt'].append(np.r_[(alt(x)['E_raw'] / e), norim(B, x) / e, q])
            if r['stop'].all(): st['stop'] = k; st['cert'] = bool(r['certified'].all()); keep['s'] = x.copy(); st['at'] = float(q.max()); st['last'] = [float(v) for v in q]
        else:
            st['aft'].append(q); st['floor_after'] += int(r['floor'].any())
            if r['floor'].all() or k >= st['stop'] + (max(on, int(.6 * st['stop'])) if on else 0): return True
        return False
    o = cases.iterate(C, w, kmax, B); st.update(o); return st, keep
def record(a, load, mode, tol=1e-8):
    t0 = time.time(); k, kw, m = spec(a); C = cases.build(k, **kw); B = Bound(C.S); seed = int(np.random.default_rng([SEED, 7]).integers(1 << 30)); C.set_load(load, seed=seed, bound=B); T = Truth(C.S); out = []; al = ALT['Bound'](C.S) if k != 'line' else None
    for loop in (0, 1):
        errs = []; st, kp = go(C, B, T, tol, m or (600 if C.solver is not None else 3500), 15, errs, al); q = np.array(st.pop('q')); aft = np.array(st.pop('aft')); alt = np.array(st.pop('alt')); rel = st.pop('relx'); ks = st.pop('k'); st.pop('rel'); st.pop('ql'); first = next((i for i, v in enumerate(rel) if v <= tol), None)
        nl = q.shape[1]; o = dict(C.info, spec=a, load=load, truth=[T.err, T.kept, T.drop], **st); o.update(median=float(np.median(q)), worst=float(q.max()), qmin=float(q.min()), true_step=first, late=None if st['stop'] is None else st['stop'] - max(first if first is not None else 10 ** 6, 3), after_least=float(aft.min()) if len(aft) else None, after_n=len(aft), rel_least=min(rel), head=np.round(q.max(1)[:40], 3).tolist(), bytes=held(B), worst_all=None)
        if len(alt): f = lambda z: [float(np.median(z)), float(z.max()), float(z[-1].max()) if st['stop'] else None]; o.update(alt_scaling=f(alt[:, :nl]), no_rim=f(alt[:, nl:2 * nl]), same_steps=f(alt[:, 2 * nl:]), worse_than_no_rim=int((alt[:, 2 * nl:] > alt[:, nl:2 * nl] * (1 + 1e-9)).sum()))
        o['span'], z = span(T, B, errs, (1e-5, 1e-7, 1e-9) if mode == 'ctl' else (1e-7,), 900 if mode == 'ctl' else 450); w = B.worst(seed=3); g = zero(B, np.hstack([w[1], B.least()])); e = T.en(np.hstack([w[1], B.least()])); o['all'] = [float(v) for v in g['E_raw'] / e]; o['sig'] = [float(B.sig[:, 0].min()), float(np.nanmin(B.sig[:, 2]))]; o['Mpiv'] = B.M.dmin
        if mode == 'ctl': control(o, C, B, T, kp, errs, loop)
        o['sec'] = round(time.time() - t0, 1); out.append(o)
        if st['stop'] is not None or C.solver is None: break
        C.solver = None; C.info.update(loop='projected CG', loop_why='the rows loop gave no stop'); al = None
    return out
def control(o, C, B, T, kp, errs, loop):
    S = C.S; rng = np.random.default_rng([SEED, 11, S.n, int(1e6 * abs(o['median'])) % 99991]); X = []; x = T.x + errs[min(12, len(errs) - 1)]; x = np.asarray(x, float); e = T.en(x - T.x)
    # sum check
    L = rng.choice(S.N, 10, replace=False); tiny = np.argsort(S.area)[:5]; f = lambda L: [B(x, drop_leaf=int(c)) for c in L]; R1, R2 = f(L), f(tiny); o['drop'] = [int(sum(r['void'].all() for r in R1)), 10, float(min(r['sum'].min() for r in R1)), int(sum(r['void'].all() for r in R2)), 5, float(min(r['sum'].min() for r in R2)), int(sum((r['E_raw'] < e).any() for r in R1 + R2))]
    # planted row defect: random row values lifted, of 1, 10 and 100 times the error's size
    d = rng.standard_normal((len(S.keep), x.shape[1])); d = S.Bk.T @ B.G(d); o['defect'] = {}
    for z in (1., 10., 100.): y = x + d * (z * e / T.en(d)); r = B(y); q = T.en(y - T.x); o['defect'][f'{z:g}'] = [int((r['E_raw'] < q).sum()), int((r['eta'] < q).sum()), len(q), float((r['E_raw'] / q).min()), (r['eta'] / q).tolist()]
    # odd vectors
    n, k = S.n, x.shape[1]; c = int(tiny[0]); sp_ = np.zeros((n, k)); sp_[S.dof[c]] = 1.; V = dict(zero=np.zeros((n, k)), ones=np.ones((n, k)), noise=rng.standard_normal((n, k)), big=1e8 * rng.standard_normal((n, k)), tiny_leaf=np.asarray(T.x, float) + sp_, tiny_leaf_small=np.asarray(T.x, float) + 1e-6 * sp_, one=np.asarray(T.x, float) + (np.arange(n) == rng.integers(n))[:, None] * 1., scaled=1.001 * np.asarray(T.x, float), nearly=np.asarray(T.x, float)); o['odd_x'] = {}
    for i, y in V.items(): r = B(y); q = T.en(y - T.x); o['odd_x'][i] = [float((r['E_raw'] / q).min()), float((r['E_raw'] / q).max()), int(r['void'].sum()), float((q / T.size).max())]
    if 's' in kp: a, b = B(kp['s'])['E'], B(kp['s'], leaf='ld')['E']; o['ld'] = float(np.abs(b / a - 1).max())
    h = lambda bd: cases.trace(C, 10, bd); a, b = h(None), h(B); o['bits'] = [a == b, len(a)]; T2 = Truth(S, 'MMD_AT_PLUS_A'); o['truth2'] = float((T.en(T.x - T2.x) / T.size).max())
def drag(C, x):
    """own: energies of the leaves with the body's motions, in long double"""
    q = np.zeros((3, 3), LD); u = np.zeros((C.p.ns, 3), LD); u[C.al] = np.asarray(x, LD) * C.sc[:, None]
    for k, z in enumerate(C.p.cells): y = z[2][:, :2 * z[1] + 3].astype(LD) @ np.vstack([u[z[0]], np.eye(3)]); q += C.mult[k] * (y.T @ y)
    return np.asarray(np.diag(q), float)
def scan(out, L, i0, i1, body='flat:0.1', n=41):
    for i in range(int(i0), int(i1)):
        d = round(-.02 + .04 * i / (n - 1), 12)
        try:
            C = cases.build('line', delta=d, levels=int(L), body=body); B = Bound(C.S); T = Truth(C.S); errs = []; st, kp = go(C, B, T, 1e-8, 3500, 0, errs); q = np.array(st['q']); D, E = drag(C, kp['s']), drag(C, T.x); o = dict(i=i, delta=d, body=body, levels=C.info['levels'], loop=C.info['loop'], leaves=C.S.N, tiny=C.info['tiny'], stop=st['stop'], cert=st['cert'], void=st['void'], nan=st['nan'], floor=st['floor_before'], under=st['under_more'], least=st['least'], median=float(np.median(q)), worst=float(q.max()), at=st['at'], drag=D.tolist(), direct=E.tolist(), builder_drag=np.diag(C.drag(kp['s'])).tolist())
        except Exception as e: o = dict(i=i, delta=d, body=body, L=int(L), error=repr(e)[:300])
        wr(out, o); print(i, d, o.get('levels'), o.get('stop'), o.get('error'), o.get('direct'), flush=True)
def wr(out, o): open(out, 'a').write(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)) + '\n')
def cmp_(a):
    import own
    k, kw, m = spec(a); C = cases.build(k, **kw); B = Bound(C.S); T = Truth(C.S); xs, tr, dr = own.truth(C.S); X = []; cases.iterate(C, lambda j, x: (X.append(x.copy()), j >= 60)[1], 61, B); er = [x - T.x for x in X]; o = dict(spec=a, truth_diff=float((T.en(T.x - xs) / T.size).max()), my_err=T.err)
    for n in (40, 60): h = [x - xs for x in X[:n]]; o[f'builder_{n}'] = own.pencil(C.S, B, h); o[f'mine_{n}'] = span(T, B, er[:n])[0]
    # longer runs and other loads: does the least go to 1 ?
    more = []; cases.iterate(C, lambda j, x: (more.append(np.asarray(x - T.x)), T.en(x - T.x).max() < 1e-12 * T.size.max() or j >= 400)[1], 401, B); o['mine_all'] = span(T, B, more)[0]; er2 = list(er)
    for s in (1, 2, 3, 4): C.set_load('random', seed=s); T2 = Truth(C.S); cases.iterate(C, lambda j, x: (er2.append(np.asarray(x - T2.x)), j >= 30)[1], 31, B)
    o['mine_60_and_random_loads'] = span(T2, B, er2, cap=900)[0]; B.worst(seed=3); z = zero(B, B.least()); o['least_all_directions'] = float(z['E_raw'][0] / T.en(B.least())[0]); q = T.en(more[0]); return o
def hang(a):
    """the energy of ONE velocity field, by central differences of its values at the quadrature points, against the sum of leaf squares; rows moved by unknowns outside the leaf; the two sides of a jump"""
    k, kw, m = spec(a); C = cases.build(k, loop='proj', **kw); p, S = C.p, C.S; B = Bound(S); rng = np.random.default_rng([SEED, 21]); x = rng.standard_normal((S.n, 1)); u = np.zeros(p.ns); u[C.al] = x[:, 0] * C.sc; tot = 0.; worst = 0.; wl = 0.
    for c in range(p.nleaf):
        s = slice(p.st[c], p.st[c + 1]); X, W = p.X[s], p.W[s]; e = p.ext[c]; h = 1e-4 * min(e[1] - e[0], e[3] - e[2]); w = 1 / (1 + p.lk * p.Ph[s]); dw = -(w * w * p.lk)[:, None] * p.dPh[s]; U = u[p.ND[c]], u[p.ND[c] + p.nn]; ev = lambda X: (lambda N: np.stack([N @ U[0], N @ U[1]], 1))(p.values(c, X)); v = ev(X); G = []
        for d in (0, 1): D = np.eye(2)[d] * h; G.append(((8 * (ev(X + D) - ev(X - D)) - (ev(X + 2 * D) - ev(X - 2 * D))) / (12 * h)) * w[:, None] + v * dw[:, d:d + 1])
        q = 2 * bz_mu() * (W * (G[0][:, 0] ** 2 + G[1][:, 1] ** 2 + .5 * (G[0][:, 1] + G[1][:, 0]) ** 2)).sum(); r = ((S.R[c] @ x[S.dof[c]]) ** 2).sum(); tot += q
        if r > 1e-6: worst = max(worst, abs(q / r - 1)); 
    leaf = sum(((R @ x[d]) ** 2).sum() for R, d in zip(S.R, S.dof)); K = sp.diags(C.sc) @ p.K[C.al][:, C.al] @ sp.diags(C.sc); o = dict(spec=a, levels=C.info['levels'], leaves=p.nleaf, jumps=C.info['leaves_beside_a_jump'], sum_against_assembled=float(leaf / (x * (K @ x)).sum() - 1), sum_against_differences=float(leaf / tot - 1), worst_leaf_against_differences=float(worst))
    y0 = S.B @ x; bad = 0; seen = 0
    for c in rng.choice(p.nleaf, 200, replace=False):
        z = rng.standard_normal((S.n, 1)); z[S.dof[c]] = x[S.dof[c]]; bad += int((abs((S.B @ z)[3 * c:3 * c + 3] - y0[3 * c:3 * c + 3]) > 0).any()); z = x.copy(); z[S.dof[c]] += 1e-3 * rng.standard_normal((len(S.dof[c]), 1)); seen += int((abs((S.B @ z)[3 * c:3 * c + 3] - y0[3 * c:3 * c + 3]) > 0).any())
    o.update(rows_moved_from_outside=bad, rows_moved_from_inside=seen, of=200); g = [0., 0]; ctl = 9.
    for (c, q, d, sd, _), X, wt, Ph, sh in p.FC:
        if p.lv[c] == p.lv[q]: continue
        a, b = p.values(c, X) @ u[p.ND[c]], p.values(q, X) @ u[p.ND[q]]; g[0] = max(g[0], float(np.abs(a - b).max() / np.abs(a).max())); g[1] += 1; i = int(np.argmax(np.abs(p.values(c, X)).max(0))); u2 = u[p.ND[c]].copy(); u2[i] *= 1 + 1e-6; ctl = min(ctl, float(np.abs(p.values(c, X) @ u2 - b).max() / np.abs(a).max()))
    o.update(jump_faces=g[1], two_sides_gap=g[0], control_gap=ctl, unknowns_a_leaf=sorted({len(d) // 2 for d in S.dof}), least_sig=float(B.sig[:, 0].min()), kernel=sorted(set(B.dims)), row_sum=float(np.abs(np.asarray(C.Braw[::3].sum(0))).max() / np.abs(C.Braw[::3]).max()), leaf_rows_rank=float(min(B.rowsv))); return o
def bz_mu(): import bz; return bz.MU
if __name__ == '__main__':
    out, mode = sys.argv[1:3]
    if mode == 'scan': scan(out, *sys.argv[3:])
    else:
        load = sys.argv[3] if mode in ('run', 'ctl') else None
        for a in sys.argv[4 if load else 3:]:
            try:
                for o in (record(a, load, mode) if load else [dict(mode=mode, **(cmp_ if mode == 'cmp' else hang)(a))]): o['mode'] = mode; wr(out, o); print({k: v for k, v in o.items() if k in ('spec', 'levels', 'loop', 'stop', 'true_step', 'median', 'worst', 'at', 'under', 'under_more', 'void', 'span', 'end', 'sec')} if load else o, flush=True)
            except Exception as e: import traceback; traceback.print_exc(limit=6); wr(out, dict(spec=a, mode=mode, load=load, error=repr(e)[:300])); print('ERROR', a, repr(e)[:200], flush=True)
