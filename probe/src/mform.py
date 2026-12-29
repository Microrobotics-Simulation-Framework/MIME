"""March of a soft body in the reading coat (form M1 of r7sin/FROZEN, unchanged), places kept on the body's own points (seat R7MAP).
python mform.py OUT case:steps:dt:cell:carry ...     settings by environment: MC (fit's length in spacings), BOX (control: one plain box map), MARKS, MID, OFF, NG, JOBS
Matter points X (fixed for ever) keep place x, stretch F, speed u. m(X): the pose the functions read = the body's own splines (rest grid, halvings, a copy an arm),
fitted afresh to the places with weight (MC hb)^4 on the squared second slopes; one matrix, made once in the rest shape."""
import sys, json, time, os, math
from look import *
from foot import *
import cases
def order(x): q = (x*8).astype(int); return np.lexsort((x[:, 1], q[:, 1], q[:, 0]))
from scipy.spatial import cKDTree
from multiprocessing import Pipe, get_context
E = os.environ.get; MC, BOX, MARKS, MID, NG, NW, JOBS = float(E('MC', .02)), int(E('BOX', 0)), int(E('MARKS', 0)), int(E('MID', 3)), int(E('NG', 5)), int(E('NW', 4)), int(E('JOBS', 4)); OFF = eval(E('OFF', '(.37, .21)')); FINE = int(E('FINE', 4)); CUTS = eval(E('CUTS', 'None')); PH = int(E('PH', 2)); FP = int(E('FP', 2))     # PH: halvings of the pose's grid against the body's
class Pose:
    """m(X) and its slopes. t: the body's form in the rest shape (its function tables)"""
    def __init__(s, t, X, w, out):
        s.t = t; s.sets = [(t.ks, None)]+([] if BOX else list(t.fine)); s.ext = [] if BOX else [e for e in t.ext if e[0] <= len(t.fine)]; s.o = [0, t.n0]; s.n = t.n0
        for _, i in s.sets[1:]: s.n += int((i >= 0).sum()); s.o.append(s.n)
        s.ne = s.n; s.n += len(s.ext); D = s.mats(X); s.Mt = D[0].T.multiply(w).tocsr(); hb = t.ks[0][t.p+1]-t.ks[0][t.p]; lam = (MC*hb)**4; W = sp.diags(w); K = D[0].T@W@D[0]+lam*(D[3].T@W@D[3]+2*D[4].T@W@D[4]+D[5].T@W@D[5]); g = K.diagonal(); s.on = np.flatnonzero(g > 1e-16*g.max()); s.d = 1/np.sqrt(g[s.on]); K = K.toarray()[np.ix_(s.on, s.on)]*s.d[:, None]*s.d; s.lu = la.cho_factor(K+1e-13*np.eye(len(K)), lower=True); s.K = K; s.c = None; s.M0 = D[0]; s.w = w; s.cond = float(1/abs(np.diag(s.lu[0])).min()); g = np.linspace(0, 1, 9)[:-1]; b = np.roll(out, -1, 0)
        s.S = np.r_[(out[:, None]+(b-out)[:, None]*g[None, :, None]).reshape(-1, 2), X]; s.MS = s.mats(s.S)[0]; s.tr = None
    def mats(s, X):
        n = len(X); r, c, v = [], [], []; t = s.t
        if s.ext: j = t.pc.find(X); G = np.stack([e[5][j] == e[4] for e in s.ext], 1)
        for k, (ks, idx) in enumerate(s.sets):
            x = [np.clip(X[:, d], t.lo[d]+1e-9, t.hi[d]-1e-9) for d in (0, 1)]; I, T = tens(ks, (t.p, t.p), *x); R = np.repeat(np.arange(n), I.shape[1]).reshape(I.shape)
            if idx is None: r.append(R.ravel()); c.append(I.ravel()); v.append(T.reshape(6, -1))
            else: J = idx[I]; q = J >= 0; r.append(R[q]); c.append(s.o[k]+J[q]-s.first(k)); v.append(T[:, q])
            for l, e in enumerate(s.ext):
                if e[0] == k: q = (I == e[1]) & G[:, l][:, None]; r.append(R[q]); c.append(np.full(q.sum(), s.ne+l)); v.append(T[:, q])
        r, c, v = np.concatenate(r), np.concatenate(c), np.concatenate(v, 1); return [sp.csr_matrix((z, (r, c)), (n, s.n)) for z in v]
    def first(s, k): i = s.sets[k][1]; return i[i >= 0].min()
    def fit(s, x):
        o = object.__new__(Pose); o.__dict__ = dict(s.__dict__); b = (s.Mt@x)[s.on]*s.d[:, None]; z = la.cho_solve(s.lu, b)
        for _ in range(4): z += la.cho_solve(s.lu, b-s.K@z)
        o.c = np.zeros((s.n, 2)); o.c[s.on] = z*s.d[:, None]; o.tr = None; return o
    def fwd(s, X): return s.mats(X)[0]@s.c
    def jets(s, X): return [m@s.c for m in s.mats(X)]
    def inv(s, x):                                 # places on or in the body only; begun at the nearest of the body's own points
        if s.tr is None: s.tr = cKDTree(s.MS@s.c)
        X = np.zeros((len(x), 2)); r = np.full(len(x), np.inf); q = np.arange(len(x))
        for k in range(int(E('STARTS', 8))):                  # from the nearest own point; what is not found, from the next nearest
            if not len(q): break
            Y = s.S[s.tr.query(x[q], [k+1])[1][:, 0]].copy(); a = np.ones(len(q)); R = np.full(len(q), np.inf); Z = Y.copy(); D = np.zeros_like(Y); on = np.arange(len(q))
            for _ in range(25):
                j = s.jets(Y[on]); d = x[q[on]]-j[0]; e = np.hypot(*d.T); g = e < R[on]; i = on[g]; Z[i] = Y[i]; R[i] = e[g]; D[i] = np.clip(np.linalg.solve(np.stack([j[1], j[2]], 2)[g], d[g][..., None])[..., 0], -.05, .05); a[i] = 1.; a[on[~g]] *= .5; on = on[R[on] > 1e-11]     # a step that does not come nearer is halved
                if not len(on): break
                Y[on] = Z[on]+a[on, None]*D[on]
            g = R < r[q]; X[q[g]] = Z[g]; r[q[g]] = R[g]; q = q[r[q] > 1e-8]
        if len(x) and r.max() > 1e-6: raise ValueError('rest place not found: %.1e at %s' % (r.max(), X[r.argmax()]))
        return s.back(X)
    def back(s, X):
        j = s.jets(X); J = np.linalg.inv(np.stack([j[1], j[2]], 2)); M = np.stack([np.stack([j[3], j[4]], 2), np.stack([j[4], j[5]], 2)], 3); N = -np.einsum('nai,nibc,nbj,nck->najk', J, M, J, J); return [np.stack([X[:, k], J[:, k, 0], J[:, k, 1], N[:, k, 0, 0], N[:, k, 0, 1], N[:, k, 1, 1]]) for k in (0, 1)]
def split(n, k=1500): return np.array_split(np.arange(n), max(1, n//k))
def poly_area(P): Q = np.roll(P, -1, 0); return .5*abs((P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]).sum())
def child(pipe, job, qs):
    try: job(pipe, qs)
    except Exception as e: pipe.send(('bad', repr(e)))
    os._exit(0)
def team(job, n, k=1500):
    """workers that each hold some batches of points; job(pipe, batches)"""
    ctx = get_context('fork'); B = split(n, k); ps = []
    for j in range(JOBS): a, b = Pipe(); p = ctx.Process(target=child, args=(b, job, B[j::JOBS])); p.start(); ps.append((p, a))
    return ps
def get(ps):
    o = []
    for p, a in ps:
        z = a.recv()
        if isinstance(z, tuple) and z[0] == 'bad': raise RuntimeError(z[1])
        o.append(z)
    return o
class Field:                                       # a solved speed, read anywhere
    def __init__(s, sc, c): s.sc, s.c = sc, c
    def read(s, x):                                # (n, 2) speeds, (n, 2, 2) slopes, in body?
        x = np.ascontiguousarray(x); o = order(x); y = x[o]; lab = Shape(s.sc.b[0].P).inside(y[:, 0], y[:, 1]).astype(int); c = s.c
        def job(pipe, qs):
            r = []
            for q in qs: gx, gy, xx, xy, yy, _ = s.sc.rows(y[q], lab[q]); r.append((q, np.stack([gy@c, -(gx@c)], 1), np.stack([np.stack([xy@c, yy@c], 1), np.stack([-(xx@c), -(xy@c)], 1)], 1)))
            pipe.send(r)
        ps = team(job, len(y)); u, g = np.zeros((len(x), 2)), np.zeros((len(x), 2, 2))
        for r in get(ps):
            for q, a, b in r: u[o[q]] = a; g[o[q]] = b
        for p, _ in ps: p.join()
        i = np.zeros(len(x), int); i[o] = lab; return u, g, i
def near_(P, x): a = P; d = np.roll(P, -1, 0)-a; t = np.clip(((x[:, None]-a)*d).sum(2)/(d**2).sum(1), 0, 1); return np.hypot(*(x[:, None]-a-t[..., None]*d).transpose(2, 0, 1)).min(1)
Field.near = lambda s, x: near_(s.sc.b[0].P, x)     # way to the outline
def feet(new, old, x, dt, tol=1e-6):               # y + dt/2 old(y) = x - dt/2 new(x), Newton; a step that does not come nearer is halved
    n = len(x); h = dt/2; b = x-h*new.read(x)[0]; Y = b.copy(); Z = b.copy(); R = np.full(n, np.inf); D = np.zeros((n, 2)); a = np.ones(n); U = np.zeros((n, 2)); I = np.zeros(n, int); on = np.arange(n); looks = 1.
    for _ in range(12):
        u, g, i_ = old.read(Y[on]); looks += len(on)/n; r = b[on]-Y[on]-h*u; e = np.hypot(*r.T); k = e < R[on]; j = on[k]; Z[j] = Y[j]; R[j] = e[k]; U[j] = u[k]; I[j] = i_[k]; D[j] = np.linalg.solve(np.eye(2)+h*g[k], r[k][..., None])[..., 0]; a[j] = 1.; a[on[~k]] *= .5; on = on[R[on] > tol]
        if not len(on): break
        Y[on] = Z[on]+a[on, None]*D[on]
    return Z, U, I, float(R.max()), looks
def held(s, reg=1e-12, it=8):
    """look, not part of the frozen form: the same lift, but measured against the largest diagonal of the number's own family, not against its own: a number that hardly any point sees is held at nought"""
    b = s.b[0]; n = s.nroom; e = [0, s.oF]+[s.oF+n*k for k in (1, 2)]+list(range(s.oZ, s.oS[0], n))+[s.oS[0], s.oS[0]+b.n0]; o = s.oS[0]+b.n0
    for _, i in b.fine: o += int((i >= 0).sum()); e.append(o)
    e = np.unique(np.r_[e, s.oQ[0], s.oX[0], s.oM[0], s.N]).astype(int); dg = np.diag(s.K).copy(); top = np.zeros(s.N)
    for a, z in zip(e[:-1], e[1:]): top[a:z] = dg[a:z].max() if z > a else 0
    i = np.flatnonzero(~s.dead_ & (top > 0) & (dg > 0)); d = 1/np.sqrt(top[i]); A = s.K[np.ix_(i, i)]*d[:, None]*d[None]; r = d[:, None]*s.F[i]; L = la.cho_factor(A+reg*np.eye(len(i)), lower=True, check_finite=False); z = la.cho_solve(L, r)
    for _ in range(it): z += la.cho_solve(L, r-A@z)
    s.res = float(abs(r-A@z).max()/abs(r).max()); s.c = np.zeros_like(s.F); s.c[i] = d[:, None]*z; s.nlive = len(i)
def run(c, steps, dt, f, carry, o):
    sh = Shape(c.P); sh.isbox = False; kw = dict(hb=.5*f, loc=f, rf=5., fine=FINE, marks=MARKS, rho=c.drho/dt, seg=.05, cuts=CUTS); t = Foot(sh, Rigid((0., 0.), 0.), c.mu, **kw); S = np.array(c.room)/2; cr = cr_([c.P+S]); M = mesh([c.P+S], c.room, fsize([c.P+S], c.room, .45, .08, .3*min(1, 1.4*f), .004, cr)); X, w0, l_ = mpts(M, NG); X, w0 = X[l_ == 1]-S, w0[l_ == 1]; k = order(X); X, w0 = np.ascontiguousarray(X[k]), w0[k]; nb = len(X)
    y = np.array([[.5, .7], [1., 2.]]); sg = np.array([[0., 0., 1., 0.], [1., 0., 0., 1.]]); dist.avg(y, sg, np.zeros((2, 1, 4))); dist.avgind(y, sg, np.zeros((2, 1))); tp0 = Foot(sh, Rigid((0., 0.), 0.), c.mu, **{**kw, 'hb': .5*f/2**PH, 'fine': FP, 'marks': 0}); ps0 = Pose(tp0, X, w0, t.out); x = c.mp.fwd(X); th = c.mp.th; F = np.broadcast_to(np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]), (nb, 2, 2)).copy(); ub = np.zeros((nb, 2)); ga = np.zeros((nb, 2, 2)); I2 = np.eye(2); pr = [int(np.hypot(*(X-r).T).argmin()) for r in c.read]; xr = c.mp.fwd(c.read); rd = c.read+1e-6*np.array([[1., .7]])*np.where(c.read > 0, -1., 1.); z = (c.read[:, 1] > c.P[:, 1].max()-1e-9) & (abs(c.read[:, 0]-c.x0) < .6*(c.w or 0)) & (c.w is not None); rd[z, 0] = c.read[z, 0]+1e-6*np.sign(c.read[z, 0]-c.x0); old = fld = None; print('matter points', nb, 'pose numbers', ps0.n, 'own', t.nt+t.nq+t.nx+t.nm, 'copies', len(t.ext), flush=True)
    for n in range(steps):
        x0, F0, u0 = x, F, ub; tm = time.time(); h = dt/2; ta = tf = 0.
        for ps in range(MID):
            ul = ub; mp = ps0.fit(x0+h*ub); Fm = np.linalg.solve(I2-h*ga, F0) if ps else F0+h*np.einsum('nab,nbc->nac', ga, F0); b = Foot(sh, mp, c.mu, **kw); sc = FScene([b], h=f, rho=c.rho/dt, off=getattr(c, 'off', OFF)); W = [b.world()]; xf, wf, l_ = pts(sc, W, NW, f); xf, wf = xf[l_ == 0], wf[l_ == 0]; k = order(xf); xf, wf = np.ascontiguousarray(xf[k]), wf[k]; nf = len(xf); uo = np.zeros((nb+nf, 2)); uo[:nb] = u0; res = looks = 0.; miss = 0; deep = 0.; t1 = time.time()
            if old is not None:
                if carry: yf, uo[nb:], i, res, looks = feet(fld, old, xf, dt, 1e-6 if ps == MID-1 else 1e-4); miss = int(i.sum()); deep = float(old.near(yf[i == 1]).max()) if miss else 0.
                else: uo[nb:] = old.read(xf)[0]
            if old is not None and E('SPY'):
                e = np.hypot(*uo[nb:].T); j = np.argsort(-e)[:3]; big = np.hypot(*u0.T).max(); yy_ = yf if carry else xf; print('  pass', ps, 'body speed %.3f' % big, 'old water speed read, largest', [(round(float(e[k]), 3), xf[k].round(6).tolist(), yy_[k].round(6).tolist(), 'in body' if i[k] else 'water', 'way %.1e' % old.near(yy_[k][None])[0]) for k in j], 'over 2x', int((e > 2*big).sum()), 'last pass water largest %.3f' % np.hypot(*u[nb:].T).max(), flush=True)
            tf += time.time()-t1; fb = c.f(X, (n+1)*dt); xb = mp.fwd(X); pt = np.r_[xb, xf]; lab = np.r_[np.ones(nb, int), np.zeros(nf, int)]; w = np.r_[w0*np.linalg.det(Fm), wf]; wm = np.r_[w0, wf]; m = np.where(lab == 1, c.rho+c.drho, c.rho)/dt; G, Gdt = c.G, c.G*h; dg = sp.diags; N = sc.N; live = ~sc.dead_
            def job(pipe, qs):
                K, R, hold = np.zeros((N, N)), np.zeros(N), []
                for q in qs:
                    for q in ([q] if lab[q[0]] == lab[q[-1]] else [q[lab[q] == 1], q[lab[q] == 0]]):
                        r = sc.rows(pt[q], lab[q], X[q] if lab[q[0]] else None); gx, gy, xx, xy, yy, _ = r; a = np.sqrt(w[q]); d_ = np.sqrt(wm[q]*m[q]); L = [dg(2*a)@xy, dg(a)@(yy-xx), dg(d_)@gx, dg(d_)@gy]; hold += [(q, r)] if lab[q[0]] else []
                        if lab[q[0]]:
                            f_, e_ = Fm[q], F0[q]; a_ = np.sqrt(w0[q]*Gdt); E1 = dg(f_[:, 0, 0]+f_[:, 1, 1])@xy+dg(f_[:, 1, 0])@yy+dg(f_[:, 0, 1])@xx; E2 = dg(f_[:, 0, 1]-f_[:, 1, 0])@xy+dg(f_[:, 1, 1])@yy-dg(f_[:, 0, 0])@xx; L += [dg(a_)@E1, dg(a_)@E2]; R -= E1.T@(G*w0[q]*(e_[:, 0, 0]-e_[:, 1, 1]))+E2.T@(G*w0[q]*(e_[:, 0, 1]+e_[:, 1, 0])); R += gy.T@(w0[q]*fb[q, 0])-gx.T@(w0[q]*fb[q, 1])
                        v = uo[q]*(wm[q]*m[q])[:, None]; R += gy.T@v[:, 0]-gx.T@v[:, 1]; A = sp.vstack(L).tocsc(); cc = np.flatnonzero((np.diff(A.indptr) > 0) & live); D = A[:, cc].toarray(); K[np.ix_(cc, cc)] += D.T@D
                pipe.send_bytes(K.tobytes()); pipe.send(R); z = pipe.recv(); out = []
                for q, (gx, gy, xx, xy, yy, _) in hold: out.append((q, np.stack([gy@z, -(gx@z)], 1), np.stack([np.stack([xy@z, yy@z], 1), np.stack([-(xx@z), -(xy@z)], 1)], 1)))
                pipe.send(out)
            tp = team(job, len(pt)); K = np.zeros((N, N)); R = np.zeros((N, 1))
            for p, a in tp:
                try: z = a.recv_bytes(); K += np.frombuffer(z).reshape(N, N)
                except ValueError: raise RuntimeError('worker stopped')
                R[:, 0] += a.recv()
            sc.K, sc.F = K, R; held(sc) if int(E('HELD', 0)) else sc.solve(reg=1e-12); cf = sc.c[:, 0]; u, gu = np.zeros((len(pt), 2)), np.zeros((len(pt), 2, 2))
            for p, a in tp: a.send(cf)
            for r in get(tp):
                for q, a, b_ in r: u[q] = a; gu[q] = b_
            for p, a in tp: p.join()
            if E('SPY'): print('  pass', ps, 'solved: body speed largest %.4f' % np.hypot(*u[:nb].T).max(), 'res %.0e' % sc.res, 'numbers largest %.1e' % abs(cf).max(), 'pose numbers %.1e' % abs(mp.c).max(), 'least water weight %.1e' % wf.min(), flush=True)
            ub, ga = u[:nb], gu[:nb]; fld = Field(sc, cf)
        u[nb:], gu[nb:], _ = fld.read(xf)           # the water's own speed, for the books only
        r = sc.rows(mp.fwd(rd), np.ones(len(rd), int), rd); vr = np.stack([r[1]@cf, -(r[0]@cf)], 1); x = x0+dt*ub; F = F0+dt*np.einsum('nab,nbc->nac', ga, Fm); xr = xr+dt*vr; new = ps0.fit(x); gap = np.hypot(*(new.fwd(X)-x).T); s2 = 2*(gu[:, 0, 0]**2+gu[:, 1, 1]**2)+(gu[:, 0, 1]+gu[:, 1, 0])**2
        o.append(dict(v=vr.tolist(), p=xr.tolist(), area=poly_area(new.fwd(t.out))/c.A, det=[float(z) for z in (np.linalg.det(F).min(), np.linalg.det(F).max())], fitgap=float(gap.max()), fitrms=float(np.sqrt(w0@gap**2/w0.sum())), feet=res, looks=looks, inbody=miss, deep=deep, miss=float(h*abs(ub-ul).max()), n=sc.nlive, res=sc.res, pts=len(pt), sec=[round(time.time()-tm), round(tf)], **cases.books(c, w0, ub, u0, F, F0, wf, u[nb:], uo[nb:], dt*float(w@s2), dt*float(w0@(fb*ub).sum(1))))); old = fld
        if '-v' in sys.argv: print(n, {k: np.round(z, 5).tolist() for k, z in o[-1].items()}, flush=True)
if __name__ == '__main__':
    for t in sys.argv[2:]:
        if t == '-v': continue
        nm, n, dt, f, ca = t.split(':'); s = time.time(); o = []; e = None
        try: run(cases.get(nm), int(n), float(dt), float(f), int(ca), o)
        except Exception as ex: e = repr(ex); import traceback; traceback.print_exc(); print('STOPPED at step', len(o), e, flush=True)
        open(sys.argv[1], 'a').write(json.dumps(dict(task='form:'+t, set=dict(MC=MC, BOX=BOX, MARKS=MARKS, MID=MID, NG=NG, NW=NW, PH=PH, FP=FP, OFF=OFF, FINE=FINE, CUTS=CUTS), sec=round(time.time()-s), stopped=e, steps=o, held=int(E('HELD', 0))))+'\n'); print(t, round(time.time()-s), 's', flush=True)
