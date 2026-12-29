"""Slots: careful solve beside the usual one, and controls that refine one place only (seat R7IN2).
python slot.py solve OUT SEED FIRST LAST [f=1/.5]      the hollow scenes, both solves
python slot.py ctl OUT SEED N [f=1,fs=.125]            one scene: controls F, W, B on the same rows, and where the error's energy sits
Rows are factored without squaring them (seat R7CON's solve), points sorted in space so that each batch has few columns."""
import sys, json, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
import fresh, fresh2, foot, look
from fresh import *
def geom(seed, n):                                 # the same draws as fresh2.make
    r = np.random.default_rng([seed, n]); A, H = r.uniform(1.4, 2.4), r.uniform(.8, 1.4); k = 1+(n % 3 == 2); P = [[-A/2, -H/2], [A/2, -H/2], [A/2, H/2]]; w = 10**r.uniform(-2, -.3, k); c = np.sort(r.uniform(-A/2+.35, A/2-.35, k)); S = []
    if k == 2 and c[1]-c[0] < w.sum()/2+.15: c = np.array([-A/4, A/4]); w = np.minimum(w, A/4)
    for c_, w_ in zip(c[::-1], w[::-1]): w_ = min(w_, 2*(A/2-abs(c_)-.12)); y = H/2-r.uniform(.3, .8)*H; P += [[c_+w_/2, H/2], [c_+w_/2, y], [c_-w_/2, y], [c_-w_/2, H/2]]; S.append((c_, w_, y))
    P += [[-A/2, H/2]]; rho = 10**r.uniform(2, 4) if n % 2 else 0.; mu = 10**r.uniform(0, 6); C = np.array([4.2, 3.05])+r.uniform(-.2, .2, 2); off = tuple(r.uniform(0, 1, 2)); return dict(P=P, S=S, A=A, H=H, rho=rho, mu=mu, C=C, off=off, th=r.uniform(0, 6.28))
class SScene(FScene):
    """controls. W: fine rest-grid splines x (sum of products of two hand-overs, and the room's own share): still on every surface. B: fine rest-grid splines x way^2 inside the body: unseen by the water"""
    def setup(s, boxes, fs):
        s.boxes, s.fk = boxes, [[knots(np.linspace(a, b, max(1, round((b-a)/fs))+1), 3) for a, b in zip(*z)] for z in boxes]; s.fn = [int(np.prod([len(k)-4 for k in z])) for z in s.fk]; nf = sum(s.fn); s.oB = s.N; s.oE = s.oB+nf; s.oU = s.oE+nf; s.N = s.oU+nf; s.dead_ = np.r_[s.dead_, np.zeros(3*nf, bool)]; return s
    def fsp(s, x):
        X, Y = s.b[0].mp.inv(x); o = 0
        for (lo, hi), ks, n in zip(s.boxes, s.fk, s.fn):
            m = np.flatnonzero((X[0] > lo[0]) & (X[0] < hi[0]) & (Y[0] > lo[1]) & (Y[0] < hi[1]))
            if len(m):
                I, T = tens(ks, (3, 3), X[0][m], Y[0][m]); a, b = np.divmod(I, len(ks[1])-4); na = len(ks[0])-4; nb = len(ks[1])-4; ok = (a >= 2) & (a < na-2) & (b >= 2) & (b < nb-2)     # 0 with slope at the box's rim
                yield m, I+o, np.where(ok, jpush((X[:, m], Y[:, m]), T), 0.)
            o += n
    def extrawater(s, x, xj, ds, U, put):
        if not hasattr(s, 'fk'): return
        n = len(x); H = []
        for k in range(len(ds)): m, h, _, _ = s.handover(k, ds, s.b[0].w); a = np.zeros((6, n)); a[:, m] = h; H.append(a)
        S1 = sum(H); E = (jmul(S1, S1)-sum(jmul(h, h) for h in H))/2
        for m, I, T in s.fsp(x): put(I+s.oE, jmul(E[:, m], T), m); put(I+s.oU, jmul(U[:, m], T), m)
    def rows(s, x, lab, X=None):
        R = super().rows(x, lab, X)
        if not hasattr(s, 'fk') or not (lab == 1).any(): return R
        q = np.flatnonzero(lab == 1); d = dist.avg(np.ascontiguousarray(x[q]), s.b[0].seg, np.zeros((len(s.b[0].seg), 0, 4)))[0].T[:6]; d = jmul(d, d); rr, cc, vv = [], [], []
        for m, I, T in s.fsp(x[q]): T = jmul(d[:, m], T); rr.append(np.repeat(q[m], I.shape[1])); cc.append((I+s.oB).ravel()); vv.append(T.reshape(6, -1))
        if not rr: return R
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); return [A+sp.csr_matrix((vv[k], (rr, cc)), A.shape) for A, k in zip(R, (1, 2, 3, 4, 5, 0))]
def make(seed, n, f=1., ctl=False, lm=(1, 2, 3), fs=.125, marg=.375, **kw):
    g = geom(seed, n); bx = [(np.array([c-w/2-marg, y-marg]), np.array([c+w/2+marg, g['H']/2+marg])) for c, w, y in g['S']]; b = Foot(Shape(g['P']), Rigid(g['C'], g['th']), g['mu'], hb=.5*f, loc=f, more=bx if ctl else (), lmore=lm if ctl else (), **kw); sc = SScene([b], h=f, rho=g['rho'], off=g['off']); g['bx'] = bx
    if ctl: sc.setup([(a-fs, b_+fs) for a, b_ in bx], fs*f)
    return sc, g
def order(x): q = (x*8).astype(int); return np.lexsort((x[:, 1], q[:, 1], q[:, 0]))
def factor(s, x, w, lab, loads, chunk=2500, square=True):
    """R with R'R = K for all columns, K itself (squared), loads"""
    o = order(x); x, w, lab = x[o], w[o], lab[o]; K = np.zeros((s.N, s.N)) if square else None; F = np.zeros((s.N, len(loads))); R = np.zeros((0, s.N)); s.nf = 0; live = np.flatnonzero(~s.dead_); pos = np.full(s.N, -1); pos[live] = np.arange(len(live)); n = len(live); R = np.zeros((3*n, n)); top = 0
    for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
        gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu); m = np.full(len(q), s.rho); s.nf = max(s.nf, int(np.diff(gx.indptr).max()))
        for i, b in enumerate(s.b): t = lab[q] == i+1; mu[t] = b.mu; m[t] += b.rho
        a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(np.sqrt(w[q]*m))@gx, sp.diags(np.sqrt(w[q]*m))@gy] if m.any() else [])).tocsc()
        for j, (i, f) in enumerate(loads):
            t = lab[q] == i+1
            if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
        c = np.flatnonzero(np.diff(A.indptr)); c = c[pos[c] >= 0]; D = A[:, c].toarray()
        if square: K[np.ix_(c, c)] += D.T@D
        if len(D) > len(c): D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]
        if top+len(D) > len(R): z = la.qr(R[:top], mode='r', check_finite=False)[0][:n]; R[:] = 0; R[:len(z)] = z; top = len(z)
        R[np.ix_(np.arange(top, top+len(D)), pos[c])] = D; R[top+len(D):top+len(D)] = 0; top += len(D)
    R = la.qr(R[:top], mode='r', check_finite=False)[0][:n]; s.live, s.R, s.K, s.F, s.pos = live, R, K, F, pos; return s
def careful(s, cols=None, delta=1e-12, tol=1e-13):
    """cols: wanted columns (mask over all numbers). -> power matrix, numbers"""
    dg = np.sqrt((s.R**2).sum(0)); i = np.flatnonzero((dg > tol*dg.max()) & (True if cols is None else cols[s.live])); d = 1/dg[i]; n = len(i); U = la.qr(np.r_[s.R[:, i]*d, delta*np.eye(n)], mode='r', check_finite=False)[0][:n]; b = d[:, None]*s.F[s.live[i]]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y); c = np.zeros_like(s.F); c[s.live[i]] = d[:, None]*z; s.n_, s.small = n, float(abs(np.diag(U)).min()); return y.T@y, c
def usual(s): s.K, k = s.K, s.K; s.solve(); return s.P
def score(P, ref): e, a, z = pct(P, ref); return dict(err=e.round(2).tolist(), mix=[round(float(a), 2), round(float(z), 2)])
def smesh(sc, W, g, a, lo, hi, fl, first, r, k):  # triangles also no larger than slot width / k in a slot and near its mouth and end
    f0 = look.fsize(W, sc.room, a, lo, hi, fl, look.cr_(W)); mp = sc.b[0].mp
    def f(x):
        X, Y = [z[0] for z in mp.inv(x)]; s = f0(x)
        for c, w, y in g['S']: d = np.hypot(np.maximum(abs(X-c)-w/2, 0), np.maximum(np.maximum(y-Y, Y-g['H']/2), 0)); s = np.minimum(s, w/k+a*d)
        return s
    M = mesh(W, sc.room, f); return look.strips(M, W, look.cuts(lo, sc.rho**-.5, r, first)) if sc.rho else M
def worst(P, Q): d = 1/np.sqrt(np.diag(Q)); w, V = la.eigh((P+P.T)/2*d*d[:, None], (Q+Q.T)/2*d*d[:, None]); k = np.argmax(abs(w-1)); return d*V[:, k]
def places(sc, g, x, lab):                         # 0 body by the slot's end corners, 1 body beside a slot, 2 body elsewhere, 3 water in a slot, 4 water near a mouth, 5 water elsewhere
    X, Y = [z[0] for z in sc.b[0].mp.inv(x)]; o = np.where(lab == 1, 2, 5)
    for c, w, y in g['S']:
        dx = np.maximum(abs(X-c)-w/2, 0); dy = np.maximum(np.maximum(y-Y, Y-g['H']/2), 0); d = np.hypot(dx, dy); e = np.hypot(dx, Y-y); o[(lab == 1) & (d < .3) & (o != 0)] = 1; o[(lab == 1) & (e < max(.1, w/2))] = 0; o[(lab == 0) & (d < 1e-9)] = 3; o[(lab == 0) & (d > 1e-9) & (d < .2) & (o != 3)] = 4
    return o
def where(sc, g, ref, cs, v, chunk=4000):          # energy of (form less triangles) for the mixture v, by place, in % of the mixture's energy
    r, _ = trirule(4); B, dB, L = FEM.p2(r); x = np.einsum('ql,tla->tqa', L, ref.V[ref.T]).reshape(-1, 2); lab = np.repeat(ref.lab, len(r)); w = ref.W.ravel(); z = ref.z@v; G = ref.G; N = ref.N
    gu = [np.einsum('tqia,ti->tqa', ref.g, z[G+p*N]).reshape(-1, 2) for p in (0, 1)]; u = [np.einsum('qi,ti->tq', B, z[G+p*N]).ravel() for p in (0, 1)]; mu = np.where(lab == 1, sc.b[0].mu, sc.mu); m = np.full(len(x), sc.rho); m[lab == 1] += sc.b[0].rho; pl = places(sc, g, x, lab); out = [np.zeros((6, 2)) for _ in cs]; tot = float(v@ref.P@v); d0 = 0.
    o = order(x)
    for q in np.array_split(o, max(1, len(o)//chunk)):
        gx, gy, xx, xy, yy, _ = sc.rows(x[q], lab[q]); a, b = gu[0][q], gu[1][q]
        for k, c in enumerate(cs):
            c_ = c@v; e = w[q]*mu[q]*((2*(xy@c_)-(a[:, 0]-b[:, 1]))**2+((yy-xx)@c_-(a[:, 1]+b[:, 0]))**2); h = w[q]*m[q]*((gy@c_-u[0][q])**2+(-(gx@c_)-u[1][q])**2); out[k][:, 0] += np.bincount(pl[q], e, 6); out[k][:, 1] += np.bincount(pl[q], h, 6)
    return [(100*z/tot).round(3).tolist() for z in out]
def wr(o, r): print(json.dumps(r), flush=True); open(o, 'a').write(json.dumps(r)+'\n')
def head(seed, n, f, g): return dict(task='%d:%d' % (seed, n), cell=f, gap=float(min(w for _, w, _ in g['S'])), mu=float('%.3g' % g['mu']), rho=float('%.3g' % g['rho']))
if __name__ == '__main__':
    kind, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); rest = sys.argv[4:]; o = dict(v.split('=') for v in rest[-1].split(',')) if '=' in rest[-1] else {}; fs_ = [float(v) for v in o.get('f', '1/.5' if kind == 'solve' else '1').split('/')]
    if kind == 'solve':
        for n in range(int(rest[0]), int(rest[1])):
            ref = None
            for f in fs_:
                sc, g = make(seed, n, f, rf=float(o.get('rf', 3)), fine=int(o.get('fine', 4)), marks=int(o.get('marks', 2))); W = [b.world() for b in sc.b]; L = ld(sc)
                if ref is None: ref, own = truths('', sc, W, L)
                t = time.time(); x, w, lab = pts(sc, W, int(o.get('ng', 5)), f); factor(sc, x, w, lab, L); t1 = time.time(); P, c = careful(sc); r = dict(**head(seed, n, f, g), set=','.join(k+'='+v for k, v in o.items() if k != 'f'), careful=score(P, ref.P), n=sc.n_, small=sc.small, d14=score(careful(sc, delta=1e-14)[0], ref.P), d10=score(careful(sc, delta=1e-10)[0], ref.P)); sc.K = sc.K; r['usual'] = score(usual(sc), ref.P); r['res'] = sc.res; wr(out, dict(**r, own=own.round(2).tolist(), sec=[round(t1-t), round(time.time()-t1)], pts=len(x)))
    if kind == 'ctl':
        n = int(rest[0]); f = fs_[0]; sc, g = make(seed, n, f, True, fs=float(o.get('fs', .125))); W = [b.world() for b in sc.b]; L = ld(sc); h = head(seed, n, f, g); t = time.time()
        q = [FEM(sc, smesh(sc, W, g, a, lo, .5, fl, c, r, k), L) for a, lo, fl, c, r, k in ((.5, .07, .004, .8, 2., 2), (.3, .045, .0015, .5, 1.7, 4))]; old, ow = truths('', sc, W, L); ref = q[1]; wr(out, dict(**h, what='judge', own=score(q[0].P, ref.P), old=score(old.P, ref.P), tri=[len(z.T) for z in q]+[len(old.T)], sec=round(time.time()-t))); t = time.time()
        M = smesh(sc, W, g, .45, .08, .35*min(1, 1.4*f), .004, .8, 2.5, float(o.get('k', 1.5))); x, w, lab = mpts(M, int(o.get('ng', 6))); factor(sc, x, w, lab, L, square=False); wr(out, dict(**h, what='factor', pts=len(x), sec=round(time.time()-t))); b = sc.b[0]
        S = {'F%d' % l: np.zeros(sc.N, bool) for l in (1, 2, 3)}; S |= {k: np.zeros(sc.N, bool) for k in 'BEU'}
        for l, j in b.exn: S['F%d' % l][sc.oS[0]+j] = True
        for e in b.ext:
            if (e[0], e[1]) in b.exj: S['F%d' % e[0]][sc.oX[0]+e[6]] = True
        nf = sc.oE-sc.oB; S['B'][sc.oB:sc.oE] = True; S['E'][sc.oE:sc.oU] = True; S['U'][sc.oU:] = True; base = ~np.any(list(S.values()), 0); keep = {}
        for nm in ('', 'F1', 'F1 F2', 'F1 F2 F3', 'E', 'U', 'B', 'E U', 'F1 F2 F3 E U', 'F1 F2 F3 B', 'E U B', 'F1 F2 F3 E U B'):
            P, c = careful(sc, base | (np.any([S[k] for k in nm.split()], 0) if nm else False)); keep[nm] = c; wr(out, dict(**h, what='form', add=nm, **score(P, ref.P), n=sc.n_, small=sc.small))
            if nm == '': v = worst(P, ref.P)
        nm = ['', 'F1 F2 F3', 'E U', 'F1 F2 F3 E U B']; e = where(sc, g, ref, [keep[k] for k in nm], v)
        for k, z in zip(nm, e): wr(out, dict(**h, what='where', add=k, stretch=[a for a, _ in z], mass=[b_ for _, b_ in z], total=round(sum(map(sum, z)), 3)))
        wr(out, dict(**h, what='sec', sec=round(time.time()-t)))
    if kind == 'band':                             # which of the .0625 splines along the slot do the work: by distance from the slot's end corners, in their own spacings
        n = int(rest[0]); f = fs_[0]; lm = tuple(int(v) for v in o.get('lm', '1/2/3').split('/')); sc, g = make(seed, n, f, True, lm=lm, fs=float(o.get('fs', .125))); W = [b.world() for b in sc.b]; L = ld(sc); h = head(seed, n, f, g); ref = FEM(sc, smesh(sc, W, g, .3, .045, .5, .0015, .5, 1.7, 4), L); b = sc.b[0]
        M = smesh(sc, W, g, .45, .08, .35*min(1, 1.4*f), .004, .8, 2.5, 1.5); x, w, lab = mpts(M, 6); factor(sc, x, w, lab, L, square=False); ce = np.array([(c+e*w_/2, y) for c, w_, y in g['S'] for e in (-1, 1)]); D = {}; S = {}
        for k, (X, Y, h_) in b.exc.items(): d = np.maximum(abs(X-ce[:, 0]), abs(Y-ce[:, 1])).min()/h_; D[k] = '%d%s' % (k[0], 'a' if d < 5 else 'b' if d < 8 else 'c')
        def add(k, c): S.setdefault(D[k], np.zeros(sc.N, bool))[c] = True
        row = {i: (l, j) for (l, (ks, idx)) in enumerate(b.fine, 1) for j, i in enumerate(idx) if (l, j) in b.exj}
        for i, k in row.items(): add(k, sc.oS[0]+i)
        for e in b.ext:
            if (e[0], e[1]) in b.exj: add((e[0], e[1]), sc.oX[0]+e[6])
        base = ~np.any(list(S.values()), 0); base[sc.oB:] = False; ks = sorted(S); top = str(lm[-1]); lists = [()]+[(k,) for k in ks]+[tuple(k for k in ks if k[1] == 'a'), tuple(k for k in ks if k[1] != 'a'), tuple(ks)]
        for nm in dict.fromkeys(lists): P, c = careful(sc, base | np.any([S[k] for k in nm], 0) if nm else base); wr(out, dict(**h, what='form', add=' '.join(nm), **score(P, ref.P), n=sc.n_, small=sc.small))
    if kind == 'toss':                             # the usual solve with the same points in another order: how much is luck?
        n = int(rest[0]); f = fs_[0]; sc, g = make(seed, n, f); W = [b.world() for b in sc.b]; L = ld(sc); ref, own = truths('', sc, W, L); x, w, lab = pts(sc, W, 5, f)
        for k in range(int(o.get('k', 6))):
            q = np.random.default_rng(k).permutation(len(x)) if k else np.arange(len(x)); sc.assemble(x[q], w[q], lab[q], L); sc.solve(); r = dict(**head(seed, n, f, g), what='toss', order=k, usual=score(sc.P, ref.P), res=sc.res)
            dg = np.sqrt(np.diag(sc.K)); i = np.flatnonzero(~sc.dead_ & (dg > 1e-13*dg.max())); e = np.linalg.eigvalsh(sc.K[np.ix_(i, i)]/dg[i][:, None]/dg[i]); r['low'] = float(e[0]); r['under'] = int((e < 1e-13).sum())
            q = np.random.default_rng(100+k).permutation(len(x)) if k else np.arange(len(x)); factor(sc, x[q], w[q], lab[q], L, square=False); r['careful'] = score(careful(sc)[0], ref.P); wr(out, r)
    if kind == 'lift':                             # the usual solve in the mesher's order, lifts by tens
        for n in map(int, rest[0].split('/')):
            f = fs_[0]; sc, g = make(seed, n, f); W = [b.world() for b in sc.b]; L = ld(sc); ref, own = truths('', sc, W, L); x, w, lab = pts(sc, W, 5, f); sc.assemble(x, w, lab, L)
            for l in (1e-13, 3e-13, 1e-12, 1e-11, 1e-10): sc.solve(reg=l); wr(out, dict(**head(seed, n, f, g), what='lift', lift=l, usual=score(sc.P, ref.P), res=sc.res))
