"""Any stuffs in a closed plane room, constant volume: one solve form, one map, laws from laws.py. Nothing here asks what a stuff is; 'rigid' = a stuff that declares its motions rigid."""
import json, math, time, numpy as np, scipy.linalg as sl, mform_r6uni as mf, unik as uk, leanb as lb, carry as Ca, field as Fd, balance as Ba, path
OPT = mf.OPT
class Form(mf.Form):
    def cells(s, X, r):
        """as before (constant volume), with the turning of the matter too: v, e = 2 vx,x, g = vx,y + vy,x, t = vx,y - vy,x"""
        g = s.reg[r]; h = s.h; I = np.floor((X-s.off)/h).astype(int); mulj = mf.mulj
        for grp in lb.groups(I):
            ij = I[grp[0]]
            for u in range(0, len(grp), 3000):
                p = grp[u:u+3000]; x = np.ascontiguousarray(X[p]); H, S, B = uk.still(x, g.seg, g.cur, g.nc, OPT['nk'], s.Ls[r], OPT['reach']*h, OPT['pair'], False, h); H = H.transpose(1, 2, 0); ix = []; J = []; pr = lambda K, Y: np.stack(list(mulj(K[:, :, None], Y))); tail = [(a, b) for a in range(3) for b in range(3)]
                for c, o in enumerate(g.mono):
                    if o: i_, Y = s.owner(o[1], x); ix += i_; J.append(pr(H[c], Y))
                if len(g.tab[0]):
                    K, D = uk.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, 0)
                    for (c, k), q in g.keys.items():
                        Kq = K[:, q].T
                        if k[0] in 'wr': i_, Y = s.owner(k, x)
                        else: b = s.col[k]; i_, Y = list(range(b, b+s.npo)), s.pol(x, s.at[k])
                        if len(i_): ix += i_; J.append(pr(mulj(H[c], Kq), Y))
                for m in range(S.shape[1]): ix += [s.new(('z', r, m, int(ij[0]+a), int(ij[1]+b)), 1, ('z', r, m)) for a, b in tail]
                J.append(uk.lattice(x, S, *(s.off+h*ij), h)); J = np.concatenate(J, 2); v = np.stack([J[2], -J[1]]); e, gg, t = 2*J[4], J[5]-J[3], J[5]+J[3]; ix = np.array(ix); q, iv = np.unique(ix, return_inverse=True)
                if len(q) < len(ix): Tm = np.zeros((len(ix), len(q))); Tm[np.arange(len(ix)), iv] = 1; v, e, gg, t = v@Tm, e@Tm, gg@Tm, t@Tm; ix = q
                yield p, ix, v, e, gg, t
    def look(s, X, r, z):
        """speed and slopes of the solved flow at points of region r"""
        o = np.zeros((len(X), 2)); G = np.zeros((len(X), 2, 2))
        if s.rigid[r]: ix, v = s.rig(X, r); w = z[ix[2]]; G[:, 0, 1] = -w; G[:, 1, 0] = w; return np.einsum('dni,i->nd', v, z[ix]), G
        for p, ix, v, e, g, t in s.cells(X, r): k = ix < len(z); y = z[ix[k]]; o[p] = np.einsum('dni,i->nd', v[:, :, k], y); e, g, t = e[:, k]@y, g[:, k]@y, t[:, k]@y; G[p, 0, 0] = e/2; G[p, 1, 1] = -e/2; G[p, 0, 1] = (g+t)/2; G[p, 1, 0] = (g-t)/2
        return o, G
    def points(s, r):
        if s.rigid[r]: X, W, _ = mf.quad(type('o', (), dict(poly=[s.G.B[r-1]], flag=[np.zeros(len(s.G.B[r-1]), bool)])), s.off, s.h, s.h/4, 6, OPT['small'], 2.)
        else: X, W, _ = mf.quad(s.reg[r], s.off, s.h, min(s.Ls[r].min(), s.h/16) if len(s.Ls[r]) else s.h/16, OPT['nq'], OPT['small'], OPT['fac'])
        return X, W
class Solved:
    def __init__(s, f, z): s.f, s.z = f, z
    def __call__(s, X):
        X = np.asarray(X); o = np.zeros((len(X), 2)); R = s.f.G.where(X); out = ~lb.inpoly(X, s.f.G.room)
        for r in range(s.f.nb+1):
            j = np.flatnonzero((R == r) & ~out)
            if len(j): o[j] = s.f.look(X[j], r, s.z)[0]
        return o
def solve(f, P, told):
    """P[r] = (X, W, sums of what the laws gave): least of a/2 |u - w|^2 + eta |D|^2 + sig : D - f u. told: {body: rigid speeds}"""
    K = np.zeros((4000, 4000)); F = np.zeros(4000)
    for r, (X, W, g) in P.items():
        n = len(X); one = lambda v: np.broadcast_to(v, (n,)); a, eta = one(g['a']), one(g['eta'])
        for p, ix, v, e, gg, t in ([(np.arange(n), *f.rig(X, r), None, None, None)] if f.rigid[r] else f.cells(X, r)):
            ix = np.asarray(ix)
            if f.N > len(F): m = 2*f.N; K2 = np.zeros((m, m)); K2[:len(K), :len(K)] = K; F = np.r_[F, np.zeros(m-len(F))]; K = K2
            w = W[p]; A = np.concatenate([v[0], v[1]])*np.sqrt(np.tile(w*a[p], 2))[:, None]; H = A.T@A; b = np.einsum('dni,nd,n->i', v, a[p][:, None]*g['w'][p]+g['f'][p], w)
            if e is not None: A = np.concatenate([e, gg])*np.sqrt(np.tile(w*eta[p], 2))[:, None]; H += A.T@A; b -= e.T@(w*g['sig'][p, 0])/2+gg.T@(w*g['sig'][p, 1])
            K[np.ix_(ix, ix)] += H; F[ix] += b
    N = f.N; K = K[:N, :N]; F = F[:N]; z = np.zeros(N); pres = []
    for k, U in told.items(): c = f.col[('r', k)]; z[c:c+3] = U; pres += [c, c+1, c+2]
    free = np.setdiff1d(np.arange(N), pres); kinds = {}; kd = np.array([kinds.setdefault(k, len(kinds)) for k in f.kind]); b = (F-K@z)[free]; k = K[np.ix_(free, free)]; d = np.diag(k).copy(); top = np.zeros(len(kinds)); np.maximum.at(top, kd[free], d); ok = d > 1e-22*d.max(); q = 1/np.sqrt(d[ok]); kf = kd[free][ok]; rg = OPT['ridge']*np.where(kf > 1, np.maximum(1, top[kf]*q**2), 1.); rg[kf == kinds.get(-1, -9)] = 0
    A = k[np.ix_(ok, ok)]*q*q[:, None]; c = sl.cho_factor(A+np.diag(rg), lower=True, check_finite=False); y = sl.cho_solve(c, b[ok]*q)
    for _ in range(3): y += sl.cho_solve(c, b[ok]*q-A@y)
    z[free[ok]] = q*y; R = K@z-F; return z, {k: R[f.col[('r', k)]:][:3] for k in told}
class World:
    """bodies: list of dict(poly, laws, rigid, told=function of time or None); fluid: laws. start: 'rest' or a list of speeds a body (functions of place)"""
    def __init__(s, room, fluid, bodies, h=1., off=(.37, .21), lens=None):
        s.room, s.h, s.off, s.b = np.array(room, float), h, off, bodies; s.laws = [fluid]+[b['laws'] for b in bodies]; s.nb = len(bodies); s.t = 0.; s.rigid = [False]+[bool(b.get('rigid')) for b in bodies]; s.out = [np.array(b['poly'], float) for b in bodies]; s.at = None; s.kin = None; s.keep = [any(k != 'speed' and k not in getattr(l, 'smooth', {}) for l in L for k in l.stores) for L in s.laws]; s.soft = [{k: (l, z) for l in L for k, z in getattr(l, 'smooth', {}).items()} for L in s.laws]; s.fun = [{} for _ in s.laws]; s.own = {}
    def form(s, out, T):
        def mat(r):
            L = s.laws[r]; mu = sum(getattr(l, 'mu', 0.)+T*getattr(l, 'm', 0.) for l in L); rho = sum(getattr(l, 'rho', 0.) for l in L); return dict(mu=None if s.rigid[r] else mu, lam=None, k=0., n=1., g0=.3, rho=rho/T, rate=0.)
        sc = dict(name='', room=s.room.tolist(), open=[], fluid=mat(0), bodies=[dict(poly=p.tolist(), mat=mat(i+1)) for i, p in enumerate(out)], loads=[], given=[None]*s.nb, drive=[], a=1.); return Form(sc, s.h, s.off)
    def gather(s, r, X, v, T, G, mir):
        g = dict(a=0., w=np.zeros((len(X), 2)), eta=0., sig=np.zeros((len(X), 2)), f=np.zeros((len(X), 2)))
        for l in s.laws[r]:
            q = l.give(v, T, G, T/2 if mir else T, 0. if mir else 1.)
            for k in ('a', 'eta'): g[k] = g[k]+q.get(k, 0.)
            if 'w' in q: g['w'] = q['w']
            if 'sig' in q: g['sig'] = g['sig']+q['sig']
            if 'f' in q: g['f'] = g['f']+q['f'](X, s.t+T/2)
        return g
    def begin(s, u0, T):
        """u0(X): speed of all matter at the start"""
        s.at = u0; s.g = u0; f = s.form(s.out, T)
        for r in range(1, s.nb+1):
            if s.keep[r]: X, V = f.points(r); s.own[r] = dict(X=X, V=V, v={k: z for l in s.laws[r] for k, z in l.start(X, u0).items() if k not in s.soft[r]})
        for r, q in enumerate(s.soft):
            for k, (l, z) in q.items(): f = s.place(r, z); v = l.start(f.X, u0)[k]; s.fun[r][k] = dict(read=lambda X, l=l, k=k: l.start(X, u0)[k], w=f.W, v=v, total=float(f.W@v), start=float(f.W@v))
        s.ov = [u0(inn(p)) for p in s.out]
    def place(s, r, z): return Fd.Field([s.room]+s.out if r == 0 else [s.out[r-1]], z['fine'], s.off)
    def spread(s, T, g):
        """what a law smooths is solved for on functions, one share after its matter has moved; no flux through a face between two stuffs"""
        for r, q in enumerate(s.soft):
            for k, (l, z) in q.items():
                f = s.place(r, z); o = s.fun[r][k]; c = Ca.carry(dict(kind='mass', read=o['read']), Ca.foot(f.X, g, T)[0]); w, big = Ba.two(f.W, c, o['w'], o['v']); p, it, ps, ch = f.step(z['law'], c, T, z['spread'], W=w, trace=0.); read = f.value(z['law'], p); v = read(f.X); s.fun[r][k] = dict(read=read, w=w, v=v, total=float(w@v), start=o['start'], big=big)
    def step(s, dt, e=1., **k):
        """share 1 - e mirrored, share e plain; force = push of the whole step over the step"""
        i = [s.brick(T, m, **k) for T, m in (((1-e)*dt, True), (e*dt, False)) if T > 0]; r = dict(i[-1]); F = {k: np.zeros(3) for k in r['F']}
        for j in i:
            for k_ in F: F[k_] = F[k_]+np.array(j['F'][k_])*j['T']/dt
        for k_ in ('rub', 'lost', 'work', 'dspring', 'springloss', 'told', 'sec', 'it'): r[k_] = sum(j[k_] for j in i)
        r['false'] = max((j['false'] for j in i), key=abs); r['one'] = min(j['one'] for j in i); r['F'] = {k_: v.tolist() for k_, v in F.items()}; r['bal'] = i[-1]['kin']-s.kin+r['dspring']+r['rub']+r['lost']+r['springloss']-r['work']-r['told'] if s.kin is not None else None; s.kin = i[-1]['kin']; return r
    def brick(s, T, mir=False, its=8, tol=1e-6):
        t0 = time.time(); g = s.g; info = {}; om = [p+T/2*v for p, v in zip(s.out, s.ov)]; xm = {r: o['X']+T/2*o['v']['speed'] if 'speed' in o['v'] else o['X'] for r, o in s.own.items()}; Gs = {r: np.zeros((len(x), 2, 2)) for r, x in xm.items()}
        for k in range(its):
            f = s.form(om, T); P = {}
            for r in range(s.nb+1):
                if s.keep[r]: X, W = xm[r], s.own[r]['V']; v = s.own[r]['v']; G = Gs[r]
                else:
                    X, W = f.points(r); G = np.zeros((len(X), 2, 2)); v = {}
                    if any('speed' in l.stores and l.rho for l in s.laws[r]): v = {'speed': Ca.carry(dict(kind='mass', read=s.at), X-T/2*g(X))}
                    else: v = {'speed': np.zeros((len(X), 2))}
                v = {**v, **{k: Ca.carry(dict(kind='mass', read=o['read']), X-T/2*g(X)) for k, o in s.fun[r].items()}}; P[r] = (X, W, s.gather(r, X, v, T, G, mir))
            told = {i+1: b['told'](s.t, s.t+T, om[i]) for i, b in enumerate(s.b) if b.get('told')}
            z, R = solve(f, P, told)
            if not np.isfinite(z).all(): raise path.Miss('the flow has no numbers')
            gn = Solved(f, z); ch = 0.; on = []
            for i, p in enumerate(om): u, _ = f.look(inn(p), i+1, z); q = s.out[i]+T/2*u; ch = max(ch, np.abs(q-p).max()/T); on.append(q)
            for r in s.own: u, Gs[r] = f.look(xm[r], r, z); q = s.own[r]['X']+T/2*u; ch = max(ch, np.abs(q-xm[r]).max()/T); s.own[r]['u'] = u; last = xm[r]; xm[r] = q
            om = on; g = gn
            if ch < tol: break
        info = dict(it=k+1, ch=float(ch), n=f.N); e = dict(kin=0., rub=0., lost=0., work=0.); vals = {}
        for r, (X, W, q) in P.items():
            u, G = f.look(X, r, z); rho = sum(getattr(l, 'rho', 0.) for l in s.laws[r]); mu = sum(getattr(l, 'mu', 0.) for l in s.laws[r]); un = 2*u-q['w'] if mir else u; e['kin'] += .5*rho*float(W@(un**2).sum(1)); e['lost'] += 0. if mir else .5*rho*float(W@((u-q['w'])**2).sum(1)); e['rub'] += T*mu*float(W@(4*G[:, 0, 0]**2+(G[:, 0, 1]+G[:, 1, 0])**2)); e['work'] += T*float(W@(u*q['f']).sum(1))
            info['one'] = min(info.get('one', 9.), float((1+T*T/4*np.linalg.det(G)).min()))
        el0 = el1 = book = sl_ = 0.
        for r, o in s.own.items():
            G = Gs[r]; J = Ca.slope(G, T); L = s.laws[r]; el0 += sum(float(o['V']@l.energy(o['v'])) for l in L if hasattr(l, 'energy')); q = P[r][2]; eta = q['eta']-sum(getattr(l, 'mu', 0.) for l in L); d = np.stack([2*G[:, 0, 0], G[:, 0, 1]+G[:, 1, 0]], 1); book += T*float(o['V']@(eta*(d**2).sum(1)+q['sig'][:, 0]*d[:, 0]/2+q['sig'][:, 1]*d[:, 1])); o['X'] = 2*xm[r]-o['X']; new = {}; sl_ += T*sum(float(o['V']@l.loss(o['v'], T, G)) for l in L if hasattr(l, 'loss') and not mir)
            for l in L:
                for k, kind in ((k, z) for k, z in l.stores.items() if k not in s.soft[r]): new[k] = (2*o['u']-o['v']['speed'] if mir else o['u']) if k == 'speed' else Ca.carry(dict(kind=kind, val=o['v'][k]), None, J)
            el1 += sum(float(o['V']@l.energy({**o['v'], **new})) for l in L if hasattr(l, 'energy')); o['v'].update(new)
            for l in L:
                if hasattr(l, 'after'): o['v'].update(l.after(o['v'], T))
        ov = [2*(q-p)/T for q, p in zip(om, s.out)]; s.ov = [2*v-w for v, w in zip(ov, s.ov)] if mir else ov; s.out = [2*q-p for q, p in zip(om, s.out)]; old = s.at if mir else None
        def at(X, g=g, old=old): Y = Ca.middle(X, g, T, tol=1e-7); return 2*g(Y)-old(2*Y-X) if mir else g(Y)
        s.at = at; s.g = g; s.t += T; s.spread(T, g); e.update(spring=el1, dspring=el1-el0, booked=book, springloss=sl_, false=el1-el0-book+sl_, T=T, told=T*sum(float(R[k]@told[k]) for k in told)); info.update(e, F={k: (-v).tolist() for k, v in R.items()}, sec=time.time()-t0); return info
    def motion(s, i):
        """body's middle, mean speed and turning rate (best fit) and turning momentum per density"""
        P = s.out[i]; r = i+1
        X, W, u = (s.own[r]['X'], s.own[r]['V'], s.own[r]['v'].get('speed')) if r in s.own else (None,)*3
        if X is None: p, v = P, s.ov[i]; c = p.mean(0); v0 = v.mean(0); y = p-c; w = float((y[:, 0]*(v-v0)[:, 1]-y[:, 1]*(v-v0)[:, 0]).sum()/(y**2).sum()); return c.tolist(), v0.tolist(), w
        A = W.sum(); c = W@X/A; v0 = W@u/A; y = X-c; return c.tolist(), v0.tolist(), float(W@(y[:, 0]*(u-v0)[:, 1]-y[:, 1]*(u-v0)[:, 0])/(W@(y**2).sum(1)))
def inn(P, e=1e-6):
    """outline corners, a hair inside"""
    a, b = np.roll(P, 1, 0), np.roll(P, -1, 0); t = P-a; t = t/np.hypot(*t.T)[:, None]; q = b-P; q = q/np.hypot(*q.T)[:, None]; n = np.stack([-(t+q)[:, 1], (t+q)[:, 0]], 1); return P+e*n/np.hypot(*n.T)[:, None]
