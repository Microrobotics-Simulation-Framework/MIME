"""fs.py out.jsonl mode budget_minutes args...: scoring driver for the frozen form bound4.Bound3h.make(4) (unchanged copies of bound.py, bound3.py, bound4.py, cases.py and what they import).
Own seed 13921543, own reference solution (sparse factor refined with long-double residuals taken leaf block by leaf block), own planted errors.
mode run : spec ...            one run with the stop (tolerance 1e-8), 15 steps past it, then planted errors, the sharpness check, dropped leaves, a planted row defect
mode tip : which n k lo hi L   n tips at distances 10^U(lo, hi), stream k; iterates 3 to 25, then planted errors
mode cnt : spec ...            the worst direction and iterates 3 to 25 for counts 3, 4, 5, 6, 8 of rim forces a leaf
spec: kind,key=val,...  kinds of cases.py plus  pair (two discs, gap=, ang=)  and  raw (cid=, any body id of drv.case_of);  pose=sK is draw K of the seed"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import cases, bound4, drv, rigsys, boxq, bench_cases as bc
LD = np.longdouble; SEED = 13921543; TOL = 1e-8; T0 = time.time()
def pose(k): r = np.random.default_rng([SEED, 1, int(k)]); return (float(r.random()), float(r.random()), float(r.random() * np.pi / 2))
_rig = cases.rig
def rig(kind, levels=1, pose=(.3, .3, 0.), gap=.01, ang=.5, cid=None, **kw):
    if kind not in ('pair', 'raw'): return _rig(kind, levels=levels, pose=pose, gap=gap, **kw)
    L = int(levels) - 1
    if kind == 'pair':
        e = np.array([np.cos(ang), np.sin(ang)]); s = 6 + gap / 2; case = dict(bc.CASES['C1.pair'], bodies=[bc.Disc(tuple(s * e), 6.), bc.Disc(tuple(-s * e), 6.)]); rule = drv.throat([(tuple(-gap / 2 * e), tuple(gap / 2 * e))], 8.); cid = f'pair:{gap!r}:{ang!r}'
    else: case, rule, _ = rigsys.body(cid, 'throat')
    p = boxq.BP(case, 1., tuple(float(v) for v in pose), rule, L, 1e-4, 10); p.assemble('BKS'); return p, cid, tuple(pose), None
cases.rig = rig
def spec(a):
    k, *z = a.split(','); kw = {}
    for q in z:
        i, v = q.split('=')
        if i == 'pose': v = pose(v[1:]) if v[0] == 's' else tuple(float(u) for u in v.split(':'))
        elif i in ('levels',): v = int(v)
        elif i not in ('which', 'where', 'body', 'loop', 'cid', 'load'): v = float(v)
        kw[i] = v
    return k, kw
def mk(a):
    k, kw = spec(a); load = kw.pop('load', 'motions'); C = cases.build(k, **kw)
    if load != 'motions': C.set_load(load, seed=SEED)
    return C
H4 = bound4.Bound3h.make(4)
class Tr:
    """reference solution; products by leaf blocks grouped by shape, in long double"""
    def __init__(T, S, it=9, order='COLAMD'):
        T.S = S; g = {}
        for c, r in enumerate(S.R): g.setdefault(r.shape, []).append(c)
        T.G = [(np.array([S.dof[c] for c in cs]), np.array([S.R[c] for c in cs]).astype(LD)) for cs in g.values()]; A = S.Bk.tocoo(); T.br, T.bc, T.bv = A.row, A.col, A.data.astype(LD)[:, None]; n = S.n; T.n = n; T.m = A.shape[0]
        T.lu = spl.splu(sp.bmat([[S.K, S.Bk.T], [S.Bk, None]]).tocsc(), permc_spec=order); b1 = -S.f.astype(LD); b2 = S.c[S.keep].astype(LD); x = np.zeros_like(b1); l = np.zeros_like(b2); T.hist = []
        for _ in range(it):
            r1 = b1 - T.K(x) - T.Bt(l); r2 = b2 - T.B(x); z = T.lu.solve(np.vstack([r1, r2]).astype(float)).astype(LD); x = x + z[:n]; l = l + z[n:]; T.hist.append(T.en(z[:n]))
        T.x, T.l = x, l; T.size = T.en(x); T.err = float((T.hist[-1] / T.size).max()); r1 = b1 - T.K(x) - T.Bt(l); r2 = b2 - T.B(x); T.res = [float(np.abs(r1).max()), float(np.abs(r2).max())]
    def Rx(T, x): return [R @ x[d] for d, R in T.G]
    def K(T, x):
        x = np.asarray(x, LD); y = np.zeros_like(x)
        for (d, R), q in zip(T.G, T.Rx(x)): np.add.at(y, d, np.swapaxes(R, 1, 2) @ q)
        return y
    def B(T, x): y = np.zeros((T.m, x.shape[1]), LD); np.add.at(y, T.br, T.bv * np.asarray(x, LD)[T.bc]); return y
    def Bt(T, l): y = np.zeros((T.n, l.shape[1]), LD); np.add.at(y, T.bc, T.bv * np.asarray(l, LD)[T.br]); return y
    def en(T, e): e = np.asarray(e, LD); return np.sqrt(sum((q * q).sum((0, 1)) for q in T.Rx(e))).astype(float)
    def soft(T, v, k=2):
        """k steps of inverse iteration on the rows' kernel: a low-energy direction"""
        for _ in range(k): v = T.lu.solve(np.vstack([v, np.zeros((T.m, v.shape[1]))]))[:T.n]; v = v / np.abs(v).max()
        return v
def zero(B, w):
    """the bound as a black box on an error w alone (load and row values zero)"""
    S = B.S; f, c = S.f, S.c; S.f = np.zeros((S.n, w.shape[1])); S.c = np.zeros((3 * S.N, w.shape[1])); r = B(w, TOL); S.f, S.c = f, c; return r
def wr(out, o): open(out, 'a').write(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)) + '\n')
def planted(C, B, T, e3, rng):
    """errors put on the reference solution, each at 2 and 100 times the stop's tolerance in energy: [seen (no stop) of loads, least E over truth]"""
    S = C.S; p = C.p; nl = S.f.shape[1]; lv = np.asarray(p.lv); top = lv.max(); cnt = np.zeros(S.n); fin = np.zeros(S.n)
    for c, d in enumerate(S.dof): cnt[d] += 1; fin[d] += lv[c] == top
    fine = (fin == cnt) if top > lv.min() else np.zeros(S.n, bool); cutl = np.zeros(S.n, bool); [cutl.__setitem__(S.dof[c], True) for c in np.flatnonzero(p.pc < 1 - 1e-9)]; sm = np.zeros(S.n, bool); sm[S.dof[int(np.argmin(S.area))]] = True
    D = dict(early=e3, cut=e3 * cutl[:, None], soft=T.soft(rng.standard_normal((S.n, nl))), noise=rng.standard_normal((S.n, nl)), spike=rng.standard_normal((S.n, nl)) * sm[:, None])
    if fine.any(): D['finest'] = e3 * fine[:, None]; D['finest_soft'] = D['soft'] * fine[:, None]
    o = {}; xs = np.asarray(T.x, float)
    for nm, d in D.items():
        en = T.en(d)
        if not (en > 0).all(): o[nm] = None; continue
        for z in (2., 100.):
            y = xs + d * (z * TOL * T.size / en); r = B(y, TOL); e = T.en(np.asarray(y, LD) - T.x); o[f'{nm}_{z:g}'] = [int((~r['stop']).sum()), nl, float((r['E_raw'] / e).min()), float((r['E_raw'] / e).max()), int(r['void'].sum())]
    return o
def after(C, B, T, xs, rng):
    S = C.S; o = {}; x = np.asarray(xs, float); e = T.en(np.asarray(x, LD) - T.x)
    L = list(rng.choice(S.N, min(6, S.N), replace=False)) + list(np.argsort(S.area)[:4]); R = [B(x, TOL, drop_leaf=int(c)) for c in L]; o['drop'] = [int(sum(r['void'].all() for r in R)), len(L), float(min(r['sum'].min() for r in R)), int(sum(r['stop'].any() for r in R))]
    d = S.Bk.T @ B.G(rng.standard_normal((len(S.keep), x.shape[1]))); o['defect'] = {}
    for z in (1., 100.): y = x + d * (z * e / T.en(d)); r = B(y, TOL); q = T.en(np.asarray(y, LD) - T.x); o['defect'][f'{z:g}'] = [int((r['E_raw'] < q).sum()), float((r['E_raw'] / q).min()), float((r['eta'] / q).min()), int(r['stop'].sum())]
    return o
def sharp(B, T, seed=3):
    """largest and least E over truth found over all directions (the form's own Lanczos gives the directions; the values are from the bound as a black box and the reference energy)"""
    w = B.worst(seed=seed); W = np.hstack([w[1], B.least()]); g = zero(B, W); return [float(v) for v in g['E_raw'] / T.en(W)]
def loop(C, B, T, kmax, on, budget, steps=None):
    st = dict(q=[], rel=[], stop=None, void=0, nan=0, under=0, under_more=0, of=0, least=9e9, sum=0., row=0.); keep = {}
    def w(k, x):
        e = T.en(np.asarray(x, LD) - T.x); st['rel'].append(float((e / T.size).max()))
        if k == 3: keep['e3'] = np.asarray(np.asarray(x, LD) - T.x, float)
        if k < 3: return False
        r = B(x, TOL); q = r['E_raw'] / e; st['of'] += len(q); st['under'] += int((r['E_raw'] < e).sum()); st['under_more'] += int((r['E_raw'] < e - 3 * T.err * T.size).sum()); st['void'] += int(r['void'].any()); st['nan'] += int(not np.isfinite(r['E_raw']).all()); st['sum'] = max(st['sum'], float(r['sum'].max()))
        if (e > 1e4 * T.err * T.size).all(): st['least'] = min(st['least'], float(q.min()))
        if st['stop'] is None:
            st['q'].append(float(q.max()))
            if r['stop'].all(): st['stop'] = k; st['cert'] = bool(r['certified'].all()); st['at'] = float(q.max()); keep['s'] = x.copy()
        if k == 12: keep['x12'] = x.copy()
        keep['x'] = x.copy(); st['last'] = k
        if steps is not None: return k >= steps
        return (st['stop'] is not None and k >= st['stop'] + on) or time.time() - T0 > 60 * budget
    st.update(cases.iterate(C, w, kmax, B)); return st, keep
def run(a, budget):
    t0 = time.time(); C = mk(a); B = H4(C.S); T = Tr(C.S); rng = np.random.default_rng([SEED, 5, C.S.n]); st, kp = loop(C, B, T, 600 if C.solver is not None else 4000, 15, budget); q = st.pop('q'); rel = st.pop('rel'); first = next((i for i, v in enumerate(rel) if v <= TOL), None)
    o = dict(C.info, spec=a, truth=[T.err] + T.res, **st); o.update(worst=max(q), median=float(np.median(q)), true_step=first, late=None if st['stop'] is None or first is None else st['stop'] - max(first, 3), rel_end=rel[-1], head=np.round(q[:30], 3).tolist(), soft4=int(np.sum(np.array([(B.s[i - 8:i] < 1e-2 * B.s[i - k]).sum() for i, k in zip(np.cumsum(B.dims), B.dims)]) > 4)))
    try: o['all'] = sharp(B, T)
    except Exception as e: o['all_error'] = repr(e)[:200]
    try: o['planted'] = planted(C, B, T, kp['e3'], rng); o.update(after(C, B, T, kp.get('s', kp['x']), rng))
    except Exception as e: o['ctl_error'] = repr(e)[:200]
    o['sec'] = round(time.time() - t0, 1); return o
def asbuilt(C, T, kp):
    """the earlier form (bound.Bound, 3 forces, squared solve) at iterates 12 and 25 of the same run: does this set of tips contain the ones where it fails?  [largest E over truth, void]"""
    try: B0 = cases.Bound(C.S); R = [B0(kp[i], TOL) for i in ('x12', 'x')]; return [float(max((r['E_raw'] / T.en(np.asarray(kp[i], LD) - T.x)).max() for r, i in zip(R, ('x12', 'x')))), int(any(r['void'].any() for r in R))]
    except Exception as e: return repr(e)[:120]
def tips(out, wh, n, k, lo, hi, lev):
    r = np.random.default_rng([SEED, 2, int(k)])
    for s in 10 ** r.uniform(float(lo), float(hi), int(n)):
        s = float(f'{s:.6g}'); o = dict(which=wh, s=s, mode='tip')
        try:
            C = cases.build('tip', which=wh, s=s, levels=int(lev)); B = H4(C.S); T = Tr(C.S, it=6); st, kp = loop(C, B, T, 26, 0, 1e9, steps=25); q = st.pop('q'); st.pop('rel'); o.update(built=asbuilt(C, T, kp), levels=C.info['levels'], tiny=C.info['tiny'], n=C.S.n, loop=C.info['loop'], truth=T.err, largest=max(q), **st); o['planted'] = planted(C, B, T, kp['e3'], np.random.default_rng([SEED, 6, C.S.n])); o['ld_over_double'] = float((B(kp['x'], TOL, leaf='ld')['E_raw'] / B(kp['x'], TOL)['E_raw']).max())
        except Exception as e: o['error'] = repr(e)[:300]
        wr(out, o); print({i: v for i, v in o.items() if i != 'planted'}, flush=True)
def cnt(a):
    C = mk(a); T = Tr(C.S); o = dict(C.info, spec=a, mode='cnt', truth=T.err); cl = bound4.Bound3h
    for ns in (3, 4, 5, 6, 8):
        try: B = cl.make(ns)(C.S); st, kp = loop(C, B, T, 26, 0, 1e9, steps=25); o[f'h{ns}'] = dict(largest=max(st['q']), void=st['void'], under=st['under_more'], all=sharp(B, T))
        except Exception as e: o[f'h{ns}'] = repr(e)[:200]
    return o
if __name__ == '__main__':
    out, mode, budget = sys.argv[1], sys.argv[2], float(sys.argv[3])
    if mode == 'tip': tips(out, *sys.argv[4:])
    else:
        for a in sys.argv[4:]:
            if time.time() - T0 > 60 * budget: wr(out, dict(spec=a, mode=mode, skipped='budget')); print('SKIPPED', a, flush=True); continue
            try: o = run(a, budget) if mode == 'run' else cnt(a); o['mode'] = mode; wr(out, o); print({k: v for k, v in o.items() if k in ('spec', 'levels', 'n', 'loop', 'stop', 'true_step', 'median', 'worst', 'at', 'under', 'under_more', 'void', 'all', 'least', 'truth', 'sec', 'h3', 'h4', 'h5', 'h6', 'h8', 'ctl_error', 'all_error')}, flush=True); print({k: o.get(k) for k in ('planted', 'drop', 'defect')}, flush=True)
            except Exception as e: import traceback; traceback.print_exc(limit=6); wr(out, dict(spec=a, mode=mode, error=repr(e)[:300])); print('ERROR', a, repr(e)[:200], flush=True)
