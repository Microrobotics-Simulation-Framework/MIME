"""score.py out.jsonl fam:i .. : the promised count against a direct solve; loads and direct solve written here, the solver under test imported unchanged"""
import sys, json, time, numpy as np, scipy.sparse as sp
import cnt, rigs
from pypardiso import PyPardisoSolver
TAU, LAM = 1.5, .4

class Direct:
    """least energy |R x|^2/2 - b.x on the rows G x = g: sparse symmetric indefinite factor, refined with the root, never with the product"""
    def __init__(s, R, G, eps=1e-10):
        s.R, s.RT, s.G, s.GT, s.n, s.m = R, R.T.tocsr(), G, G.T.tocsr(), R.shape[1], G.shape[0]
        K = (s.RT @ R).tocsr(); M = sp.triu(sp.bmat([[K + 1e-15 * sp.identity(s.n), s.GT], [G, -eps * sp.identity(s.m)]]), format='csr'); M.sort_indices(); s.M = M; s.ps = PyPardisoSolver(mtype=-2)
        for i, v in {1: 1, 2: 2, 8: 2, 10: 13, 11: 1, 13: 1, 21: 1}.items(): s.ps.set_iparm(i, v)
        s.ps.factorize(M)
    def __call__(s, b, g=None, it=12):
        g = np.zeros((s.m, b.shape[1])) if g is None else g; x, p = np.zeros_like(b), np.zeros((s.m, b.shape[1])); s.hist = []
        for k in range(it):
            z = s.ps.solve(s.M, np.asfortranarray(np.concatenate([b - s.RT @ (s.R @ x) - s.GT @ p, g - s.G @ x]))); d = z[:s.n]; x = x + d; p = p + z[s.n:]
            s.hist.append(float((np.linalg.norm(s.R @ d, axis=0) / np.maximum(np.linalg.norm(s.R @ x, axis=0), 1e-300)).max()))
            if k > 1 and (s.hist[-1] < 1e-14 or s.hist[-1] > .5 * s.hist[-2]): break
        return x

def en(s, x): return np.linalg.norm(s.R @ x, axis=0)

def cg(s, M, b, xs, kmax=70, tol=1e-8, cert=None):
    """conjugate gradients on one load b (multiplier already off); steps until the true energy error is under tol, slowest and fastest vector"""
    x = np.zeros_like(b); r = b.copy(); e0 = en(s, xs); Z, Rr, al, be, h = [], [], [], [], []; d = None; hit = None; ct = None
    for k in range(1, kmax + 1):
        z = s.back(M(r)); rz = float((r * z).sum())
        if not np.isfinite(rz) or rz <= 0: break
        Z.append(z[:, 0] / np.sqrt(rz)); Rr.append(r[:, 0] / np.sqrt(rz)); d = z if d is None else z + rz / old * d
        if len(al): be.append(rz / old)
        q = s.K(d); al.append(rz / float((d * q).sum())); x = x + al[-1] * d; r = r - al[-1] * q; r = r - (np.array(Rr).T @ (np.array(Z) @ r)); old = rz; e = float((en(s, x - xs) / e0)[0]); h.append(e)
        if e < tol and hit is None:
            hit = k
            if cert: ct = float(np.sqrt(abs((r * cert[0](r)).sum()) / cert[1]) / e0[0] / e)
            if k >= 14: break
        if hit and k >= hit + 3 or len(h) > 25 and min(h[-12:]) > .5 * min(h[:-12]) and min(h) < 1e-5: break
    while al and not (np.isfinite(al[-1]) and al[-1] != 0): al.pop(); h = h[:len(al)]; be = be[:max(len(al) - 1, 0)]
    n = len(al); out = dict(steps=hit, best=min(h) if h else 1., ran=n, cert=ct)
    if n == 0: return out, None, None
    T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)])
    for i in range(n - 1): T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    w, Q = np.linalg.eigh(T); out.update(lo=float(w[0]), hi=float(w[-1])); f = lambda j: (np.array(Z[:n]).T @ (Q[:, j] * (-1.)**np.arange(n)))[:, None]; return out, f(0), f(-1)

def cheb(s, M, a, b, N, f):
    t = (b + a) / 2; de = (b - a) / 2; s1 = t / de; rho = 1 / s1; x = np.zeros_like(f); r = f.copy(); d = s.back(M(r)) / t
    for k in range(N): x = x + d; r = r - s.K(d); rn = 1 / (2 * s1 - rho); d = rn * rho * d + 2 * rn / de * s.back(M(r)); rho = rn
    return x, r

def setup(rig, pl, H, tau=TAU, lam=LAM):
    old = cnt.case; cnt.case = lambda c, h: (rig, pl)
    try: s = cnt.Tiles('x', H, tau, 1)
    finally: cnt.case = old
    return s

def go(out, cid, arms=1):
    t0 = time.time(); fam, i = cid.split(':'); rig, pl, H, words = rigs.scene(fam, i); o = dict(case=cid, words=words, H=H); np.seterr(all='ignore')
    s = setup(rig, pl, H); n = s.n; Q0, c0 = s.coarse(); cy = [cnt.Cyc(s, T['cells']) for T in s.T]; L = [cnt.look(s, t, c, LAM) for t, c in enumerate(cy)]; ex = [l[2] for l in L]
    Q1, c1 = s.coarse(True, ex) if any(e.shape[1] for e in ex) else (Q0, c0); qr = max(min(l[0] for l in L), LAM); k0 = int(s.onleaf.max()); lo = qr / TAU; N = cnt.steps(lo, k0)
    vol = min(l.vol for l in s.dc.leaves); sc = [v for a in s.info for v in [a['short']]]
    o.update(n=n, leaves=s.nl, volmin=float(vol), k0=k0, N=N, qmin=float(min(l[0] for l in L)), slow=sum(len(l[3]) for l in L), graph_fail=s.graph_fail, coarse=c0, coarse_s=c1, marks=dict(short=int(sum(sc)), strip_short=int(s.strip_short), top=float(max(l[1] for l in L)) - 1, asym=float(max(l[4] for l in L)), cut=int(sum(a['cut'] for a in s.info)), rows=float(c1['rows']), nxt=float(max(a['nxt'] for a in s.info)), ccut=c1['cut'], cgap=s.cgap, smin=float(min(a['smin'] for a in s.info))), sel=[S.shape[1] for S in s.sel], t_set=round(time.time() - t0))
    def Mc(r):
        x = np.zeros_like(r)
        for c in cy: u, v = c.solve(r, 1); x[u] += v
        return x
    hyb = lambda Q, M1: (lambda r: (lambda z: (lambda y: z + y - Q(s.K(y)))(M1(r - s.K(z))))(Q(r))); glob = lambda r: (s.sv.cycle((r.T / s.sc).T).T / s.sc).T; M = hyb(Q1, Mc)
    # loads: white in energy; a smooth force; then the solver's own slowest and fastest vector added at equal energy
    rng = np.random.default_rng([rigs.SEED, 77, int(i)]); D = Direct(s.R, s.Gn); X = np.zeros((n, 1)); w = rng.standard_normal(3)
    for j, k in enumerate(s.dc.keys):
        if k[0] == 'p': y = np.array(k[1:]) / 2 - 8; X[3 * j:3 * j + 3, 0] = [np.sin(.5 * y[1] + w[0]), y[2] / 5 + .3 * np.cos(.4 * y[0]), np.sin(.3 * y[0] + .2 * y[1] + w[1])]
    X /= s.sc[:, None]; b = np.hstack([s.RT @ rng.standard_normal((s.R.shape[0], 1)), s.RT @ (s.R @ X)]); xs = D(b); o['ref'] = D.hist
    y = D(s.RT @ (s.R @ xs)); o['ref_self'] = float((en(s, y - xs) / en(s, xs)).max()); o['ref_rows'] = float(abs(s.Gn @ xs).max() / abs(xs).max())
    def strip(b):
        if not s.gr: return b
        return b - s.G.T @ s.dc.pj(s.gr.read((b.T / s.sc).T))
    b = strip(b); e0 = en(s, xs); b, xs = b / e0, xs / e0
    r, vl, vh = cg(s, M, b[:, :1], xs[:, :1]); o['cg_white'] = r; o['cg_smooth'] = cg(s, M, b[:, 1:2], xs[:, 1:2])[0]
    add = []
    for v in (vl, vh):
        if v is not None and np.isfinite(v).all(): v = D(s.RT @ (s.R @ v)); add.append(v / en(s, v))
    for v in add: x3 = xs[:, :1] + v; e = en(s, x3); xs = np.hstack([xs, x3 / e]); b = np.hstack([b, strip(s.RT @ (s.R @ x3)) / e])
    if len(add): o['cg_slow'] = cg(s, M, b[:, 2:3], xs[:, 2:3])[0]
    def err(x): e = D(b0 - s.RT @ (s.R @ x), -(s.Gn @ x)); return en(s, e) / en(s, xs), abs(s.Gn @ x).max(0) / abs(x).max(0)
    b0 = s.RT @ (s.R @ xs)
    x, rr = cheb(s, M, lo, k0, N, b); a, rw = err(x) if np.isfinite(x).all() else (np.full(b.shape[1], np.inf),) * 2; o['err'] = a.tolist(); o['rows'] = rw.tolist(); o['err_diff'] = (en(s, x - xs)).tolist()
    o['cert'] = [float(np.sqrt(abs(rr[:, j] @ M(rr[:, j:j + 1])[:, 0]) / lo)) for j in range(b.shape[1])]
    # controls: the slow vectors not made coarse but the same promise; the tile functions left out altogether
    Qn, cn = s.coarse(False); o['coarse_none'] = cn; bw = b[:, -2:] if len(add) else b
    o['ctl_slow'] = (lambda x: en(s, x - xs[:, -bw.shape[1]:]).tolist())(cheb(s, hyb(Q0, Mc), lo, k0, N, bw)[0]); o['ctl_none'] = (lambda x: en(s, x - xs[:, -bw.shape[1]:]).tolist())(cheb(s, hyb(Qn, Mc), lo, k0, N, bw)[0]); o['t'] = round(time.time() - t0)
    for a, Mg in dict(T=glob, G0=hyb(Qn, glob), G=hyb(Q0, glob), Gs=hyb(Q1, glob)).items():
        r, v, _ = cg(s, Mg, b[:, :1], xs[:, :1], cert=(M, lo)); o[a] = r
        if v is not None and np.isfinite(v).all(): v = D(s.RT @ (s.R @ v)); x3 = xs[:, :1] + v / en(s, v); e = en(s, x3); o[a + '_slow'] = cg(s, Mg, strip(s.RT @ (s.R @ x3)) / e, x3 / e, cert=(M, lo))[0]
        o[a + '_smooth'] = cg(s, Mg, b[:, 1:2], xs[:, 1:2])[0]
    o['t2'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n'); print(json.dumps({k: v for k, v in o.items() if k not in ('sel',)}, default=str), flush=True)

if __name__ == '__main__':
    for c in sys.argv[2:]:
        try: go(sys.argv[1], c)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
