"""step.py: the solver with its stops, the step (R14 to R16, R19, R21), the march and its books."""
import sys, time, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import form as fo, push as pu

class Stop(Exception): pass
def factor(A, spd):
    """a direct factor. spd: Cholesky, so a pivot at or below nought stops the run."""
    s = PyPardisoSolver(mtype=2 if spd else 11); A = sp.csr_matrix(sp.triu(A) if spd else A); A.sort_indices(); A.eliminate_zeros(); s.set_iparm(8, 2)
    if spd: d = A.diagonal(); (d <= 0).any() and (_ for _ in ()).throw(Stop('a function has no energy')); w = 1/np.sqrt(d); A = sp.csr_matrix(sp.diags(w)@A@sp.diags(w)); A.sort_indices()
    else: w = None
    try: s.factorize(A)
    except Exception as e: s.free_memory(everything=True); raise Stop('pivot: '+str(e)[:80])
    def solve(b):
        b = np.asarray(b, float); u = b if w is None else (w*b.T).T; x = s._call_pardiso(A, np.asfortranarray(u)) if False else s.solve(A, np.asfortranarray(u)); return x if w is None else (w*x.T).T
    solve.free = lambda: s.free_memory(everything=True); return solve
def told_solve(A, load, told, val, spd, U=None, c=None):
    """A x = load with x[told] = val; the rows of the told ones are left over: returns x and A x - load there. load, val may have two columns. U c U': a few dense rows added to A."""
    n = A.shape[0]; fr = np.ones(n, bool); fr[told] = False; fr = np.flatnonzero(fr); A = A.tocsr(); x = np.zeros_like(load); x[told] = val; ad = (lambda x: A@x) if U is None else (lambda x: A@x+U@(c@(U.T@x))); b = (load-ad(x))[fr]; f = factor(A[fr][:, fr], spd)
    if U is None: x[fr] = f(b).reshape(b.shape)
    else:
        u = U[fr]; Z = f(u).reshape(u.shape); S = np.eye(len(c))+c@(u.T@Z)
        for k in range(3): y = f(b).reshape(b.shape); x[fr] += y-Z@np.linalg.solve(S, c@(u.T@y)); b = (load-ad(x))[fr]       # twice more on what is left: rounding
    f.free()
    if not np.isfinite(x).all(): raise Stop('not finite')
    return x, ad(x)[told]-load[told]
q2 = (.5-1/np.sqrt(12), .5+1/np.sqrt(12))

class March:
    """one body of water with its bodies; pose, rate: told motion as functions of time (None for a free body); push_mean(t0, t1): outer push."""
    def __init__(s, F, q0, pose=None, rate=None, push_mean=None, free=(), passes=1, two=False, end=False, alarm=True, rule='page', way=0, con=0, tol=1e-5, gtol=1e-3, curve=1, skew=True, tie=True, follow=False, points=None, log=print):
        s.rule, s.way, s.con, s.tol, s.gtol, s.curve = rule, way, con, tol, gtol, curve; s.Y = pu.Way(F); s.fixed = [b for b in range(F.nb-1) if b not in free] if len(free) else []; s.end, s.tie, s.follow, s.points = end, tie, follow, points; s.F, s.pose, s.rate, s.push, s.free, s.passes, s.two, s.alarm, s.skew, s.log = F, pose, rate, push_mean, list(free), passes, two, alarm, skew, log; s.nb = F.nb-1; s.fr = np.array([3*b+k for b in s.free for k in range(3)], int); s.t = 0.; s.q = np.array(q0, float).reshape(-1, 3); s.v = np.zeros_like(s.q); s.x = np.zeros(F.n); s.xo = None; s.p = None; s.rl = None; s.k = 0; s.vo = s.v.copy(); s.M0 = s.mats(s.q, None, 1)[1]; s.hist = []; s.dn = s.dold = None; s.talk = False; s.learn = False; s.inner = True; s.k0 = None; s.R0 = s.R1 = None
    def mats(s, q, v, want):
        F = s.F; crossed(F, q); c = F.place(q, v); pc = F.pieces(c); e = pc[1].sum()-F.area+sum(F.solid)
        if abs(e) > 1e-9*F.area: raise Stop('area of the weights off by %.1e' % e)
        M, K, _ = F.sums(c, pc, want); Mw, Kw = F.weakm(c); M = M+F.solids(); Mt = M+F.eps*Mw; return (c, pc), Mt, M, None if K is None else K+F.eps*Kw, K
    def carry(s, C2, S2, M0, M1, dt, load, told, val):
        """R14: the two unknown flows a, b of the straight way x(s) = a + s (b - a)."""
        Mb = (C2[0]+C2[1])/2; A = M0/2; B = Mb/2; C = -Mb/2; D = M1/2
        for S, z in zip(S2, q2): A = A+dt/2*(1-z)**2*S; B = B+dt/2*z*(1-z)*S; C = C+dt/2*z*(1-z)*S; D = D+dt/2*z*z*S
        n = s.F.n; G = sp.bmat([[A, B], [C, D]], 'csr'); L = np.concatenate([M0@load, np.zeros_like(load)]); y, r = told_solve(G, L, np.concatenate([told, told+n]), np.concatenate([val, val]), False); m = len(told); return y[:n], y[n:], r[:m]+r[m:]
    def step(s, dt, q1, v1, vg=None):
        """one step to the places q1 with the end speeds v1 told for every body (free ones: the trial); vg: the grids' speeds of free bodies. Returns a dict; changes nothing kept."""
        F = s.F; told = F.told; stb = np.ones(3*s.nb, bool); stb[s.fr] = False; tb = np.flatnonzero(stb); t0 = s.t; plain = not (s.two and s.k >= 2); info = {}
        geo = []
        for z in q2:
            q, v = (s.pose(t0+z*dt), s.rate(t0+z*dt)) if s.pose else (np.zeros_like(s.q), np.zeros_like(s.q))
            if len(s.free): q, v = np.array(q, float), np.array(v, float); q[s.free] = (s.q+z*(q1-s.q))[s.free]; v[s.free] = ((q1-s.q)/dt)[s.free]
            if len(s.free) and s.way: q = s.Y.at(s.q, q1, z, s.fixed); v = s.Y.rate(s.q, q1, z, s.fixed)/dt
            g, Mt, _, Kq, _ = s.mats(q, v, 3 if s.con else 1); geo.append((g, Mt, np.ravel(v), Kq))
        if (len(s.free) or s.con or s.rule != 'page') and s.k0 is None: s.k0 = s.mats(s.q, None, 3)[3]
        g1, M1, M1o, K1, K1o = s.mats(q1, v1, 3); x0 = s.x; xo = x0 if s.xo is None else s.xo; M0 = s.M0; load = x0[:, None] if plain else np.stack([x0, s.p], 1); val = np.ravel(s.v)[tb][:, None] if plain else np.stack([np.ravel(s.v)[tb], np.ravel(s.vo)[tb]], 1)
        a, b = x0, 2*x0-xo                                                 # first guess of the flow in the step (R14): x0 + s (x0 - x-1)
        if s.follow: zz = F.zc[F.zc >= 0]; fol = [np.linalg.solve(k[:, zz][zz].toarray(), k[:, zz][told].toarray().T) for k in (s.k0, K1)]
        for k in range(s.passes):
            S2 = []
            for (g, _, v, Kq), z in zip(geo, q2):
                c = a+z*(b-a); c = c.copy(); e = v-c[told]; c[told] = v
                if s.follow: c[zz] -= ((1-z)*fol[0]+z*fol[1])@e                # the constants follow the change of the speeds: least friction of the change
                if s.con: zz = F.zc[F.zc >= 0]; G = lambda K, y: (lambda k: np.linalg.solve(k+np.diag(1e-13*k.diagonal()), K[:, zz].T@y))(K[:, zz][zz].toarray()); d0 = G(s.k0, x0); s.dn = d0; c[zz] += (d0+(z*(d0-s.dold) if s.con == 3 and s.dold is not None else 0) if s.con != 2 else 0)-G(Kq, c)      # A: each constant keeps its distance from that of least friction
                N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2 if s.skew else N)
            aa, bb, r = s.carry([x[1] for x in geo], S2, M0, M1, dt, load, told[tb], val); a, b = aa[:, 0], bb[:, 0]
            if s.end and k < s.passes-1: b = told_solve((M1+dt*K1).tocsr(), (M1@b)[:, None], told, np.ravel(v1)[:, None], True)[0][:, 0]        # TEST ONLY (end=1): c on the straight way from a to the first pass's flow AFTER friction
        b = bb[:, 0]; th = dt if plain else 2*dt/3; d = b if plain else (4*b-bb[:, 1])/3; L = (M1@d)[:, None]; U = c = None; K = K1; hold = told[tb] if len(s.free) else told
        if len(s.free):                                                      # R16: friction half at the start place, half at the end place, the constants tied by T = 1 - B (G_0 - G_1)
            way = ((q1-s.q)/dt).ravel(); v1 = np.where(stb, way, 0.).reshape(-1, 3); L[told[s.fr], 0] += dt*np.ravel(s.push(t0, t0+dt))[s.fr]; K = (K1+s.k0)/2 if s.rule == 'page' else K1+s.swing(q1, K1) if s.rule != 'end' else K1
            if s.tie and s.rule == 'page': z = F.zc[F.zc >= 0]; k0, k1 = s.k0[:, z].toarray(), K1[:, z].toarray(); D = np.linalg.solve(k0[z], k0.T)-np.linalg.solve(k1[z], k1.T); U = np.concatenate([D.T, k0], 1); m = len(z); I = np.eye(m); c = th/2*np.block([[k0[z], -I], [-I, np.zeros((m, m))]])
        slope = None; tv = np.ravel(v1)[tb if len(s.free) else slice(None)][:, None]
        if len(s.free) and s.rule not in ('page', 'end'): ix = told[s.fr]; E = np.zeros((F.n, len(ix))); E[ix, np.arange(len(ix))] = 1; L = np.hstack([L, E]); tv = np.hstack([tv, np.zeros((len(tv), len(ix)))])
        x, r2 = told_solve((M1+th*K).tocsr(), L, hold, tv, True, U, c)
        if L.shape[1] > 1: S = np.linalg.inv(x[ix, 1:]); slope = np.eye(len(ix))-dt*np.linalg.solve(S, s.dR[np.ix_(s.fr, s.fr)]); s.S = S; L = L[:, :1]; r2 = r2[:, :1]      # of the miss by the end places: film impulse = its mean, so its slope is the end's friction
        x = x[:, 0]
        if len(s.free): y = np.zeros((3*s.nb, 1)); y[tb] = r2; r2 = y
        R1 = np.zeros(3*s.nb); R1[tb] = r[:, 0]
        if plain: f = (R1+r2[:, 0])/dt
        else: Rb = np.zeros(3*s.nb); Rb[tb] = r[:, 1]; f = r2[:, 0]/th+(2*R1-(Rb+s.rl)/2)/dt
        Kx = K@x if U is None else K@x+U@(c@(U.T@x))/th; wp = dt*float(np.ravel(s.push(t0, t0+dt))[s.fr]@x[told[s.fr]]) if len(s.free) else 0.; ex = lambda M, y: .5*y@(M@y); info = dict(energy=ex(M1o, x), weak=ex(M1, x)-ex(M1o, x), loss=dt*(x@(K1o@x)), weak_loss=dt*(x@(K1@x)-x@(K1o@x)), work=wp+float(R1@np.ravel(s.v)+r2[:, 0]@np.ravel(v1)) if plain else dt*float(f@np.ravel(v1)))
        e0 = ex(M0, x0); eb = ex(M1, b); info['book1'] = eb-e0+ex(M0, a-x0)-R1@np.ravel(s.v); info['book2'] = (ex(M1, x)-eb+ex(M1, x-b)+dt*x@Kx-r2[:, 0]@np.ravel(v1)-wp) if plain else 0.; info['lost_by_step'] = ex(M0, a-x0)+(ex(M1, x-b) if plain else 0.)
        if len(s.free): info['loss'] = dt*float(x@Kx); info['weak_loss'] = 0.
        if not plain: info['own'] = (x@(M1@x)+(2*x-b)@(M1@(2*x-b)))/4; info['own_before'] = (b@(M1@b)+(2*b-bb[:, 1])@(M1@(2*b-bb[:, 1])))/4
        if not plain: i2 = r2[:, 0]@np.ravel(v1)*dt/th; info['book_own'] = info['own']-info['own_before']+dt*x@Kx-i2+ex(M1, x-2*b+bb[:, 1])/2; info['own_rise'] = info['own']-info['own_before']+dt*x@Kx-i2
        if not np.isfinite(list(info.values())).all(): raise Stop('energy not finite')
        info['push'] = (f+s.swing(q1, K1, True)@np.ravel(v1)).tolist() if not len(s.free) and s.rule not in ('page', 'end') else None; info.update(slope=slope, force=f, x=x, K1=K1, b=b, M1=M1, r1=R1, g1=g1, points=len(g1[1][1]), pieces=len(g1[1][3])); return info
    def start(s, v):
        """bodies thrown at once: the flow of least energy with their speeds"""
        s.v = np.array(v, float).reshape(-1, 3); s.vo = s.v.copy(); z = np.zeros((s.F.n, 1)); s.x = told_solve(s.M0.tocsr(), z, s.F.told, s.v.reshape(-1, 1), True)[0][:, 0]; s.e_start = .5*s.x@(s.M0@s.x)
    def own(s, K):
        """the form's own rest resistance: K with every amount but the bodies' speeds at its least"""
        T = s.F.told; f = np.setdiff1d(np.arange(s.F.n), T); K = K.tocsr(); B = K[f][:, T].toarray(); A = K[f][:, f]; z = factor((A+sp.diags(1e-13*A.diagonal())).tocsr(), True); Y = z(B).reshape(B.shape); z.free(); R = K[T][:, T].toarray()-B.T@Y; return (R+R.T)/2
    def swing(s, q1, K1, plain=False):
        """Rm - R1 on the bodies' rows. law: closed film law only; mid: and the form's own less the law's at the half-way place; own3: no film law, the form's own at start, middle, end; twice: planted, the end value not taken off; straight3: own3 with plain weights 1/6, 4/6, 1/6 (planted); noT: own3 read with the speeds as they are (planted)"""
        Y, q0, ru, F = s.Y, s.q, s.rule, s.F
        if ru in ('law', 'mid', 'twice'):
            A = F.mu*(Y.mean(q0, q1)-(0 if ru == 'twice' else Y.table(q1)))
            if ru == 'mid': h = Y.at(q0, q1, .5, s.fixed); A = A+s.own(s.mats(h, None, 3)[3])-F.mu*Y.table(h)-s.own(K1)+F.mu*Y.table(q1)
        elif ru == 'own5':                                                   # the three-place mean once for each half of the way: for films that close while others open
            own = lambda q: s.own(s.mats(q, None, 3)[3]); h = Y.at(q0, q1, .5, s.fixed); Rh = own(h); s.R1 = s.own(K1); A = -s.R1; c = lambda q, R: (lambda T: T.T@R@T)(Y.turned(q0, q1, q))
            for l, P, Q, Rp, Rq in ((0., q0, h, s.R0 if s.R0 is not None else s.own(s.k0), Rh), (.5, h, q1, Rh, s.R1)): a, b = Y.gaps(P), Y.gaps(Q); k = abs(np.log(a/b)).argmax(); u, w = pu.weights3(a[k]/b[k]); m = Y.at(q0, q1, l+u/2, s.fixed); A = A+(w[0]*c(P, Rp)+w[1]*c(m, own(m))+w[2]*c(Q, Rq))/2
        else:
            a, b = Y.gaps(q0), Y.gaps(q1); k = abs(np.log(a/b)).argmax(); u, w = pu.weights3(a[k]/b[k])
            if ru == 'straight3': u, w = .5, np.array([1, 4, 1])/6
            h = Y.at(q0, q1, u, s.fixed); R = [s.R0 if s.R0 is not None else s.own(s.k0), s.own(s.mats(h, None, 3)[3]), s.own(K1)]; T = [np.eye(len(R[0])) if ru == 'noT' else Y.turned(q0, q1, z) for z in (q0, h, q1)]; s.R1 = R[2]; A = sum(c*(t.T@r@t) for c, t, r in zip(w, T, R))-R[2]; s.w3 = w.tolist()
        i = F.told; A = (A+A.T)/2; s.dR = A
        if plain: return A
        return sp.csr_matrix((A.ravel(), (np.repeat(i, len(i)), np.tile(i, len(i)))), shape=(F.n, F.n))
    def advance(s, dt, deep=0):
        t1 = s.t+dt; w = time.time()
        if len(s.free):
            try: q1, v1, o, trials = s.balance(dt, t1)
            except (NotSettled, Crossed) as e:                                # Crossed: the straight way of a trial cuts through a skin half way
                if deep == 4: raise Stop('after four halvings: '+str(e))
                s.log('HALVED at t %.5f, step %g: %s' % (s.t, dt, e)); s.advance(dt/2, deep+1); return s.advance(dt/2, deep+1)
        else: q1, v1 = s.pose(t1), s.rate(t1); o = s.step(dt, q1, v1); trials = 1
        if s.alarm: c, pc = o['g1']; al, wa = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x'], True); o['water_energy'], o['water_loss'] = wa[0]/2, wa[1]*dt; base = s.F.sums(c, pc, 8, o['x']) if len(s.free) else [0, o['loss']/dt]; o['alarm'] = al[1]/max(base[1], 1e-300)-1; o['weight_areas'] = al[3:3+s.F.nb].tolist(); abs(o['alarm']) > 1e-3 and s.log('ALARM t %.4f: friction summed again differs by %.2e' % (t1, o['alarm']))
        s.xo, s.vo = s.x, s.v; s.x, s.p, s.rl, s.M0, s.k0 = o['x'], o['b'], o['r1'], o['M1'], o['K1']; s.dold = s.dn; s.R0 = s.R1; s.q, s.v, s.t, s.k = np.array(q1, float), np.array(v1, float), t1, s.k+1; h = {k: v for k, v in o.items() if k not in ('x', 'b', 'M1', 'g1', 'r1', 'K1', 'slope') and v is not None}; h.update(t=t1, q=s.q, v=s.v, trials=trials, step=dt, flow=[] if s.points is None else s.F.flow(o['g1'][0], o['x'], s.points).tolist(), gap=float(gaps(s.F, s.q).min()), wall=time.time()-w); s.hist.append(h); return h
    def ahead(s, q, vf, dt, p, full):
        """solver only, changes no answer: the next trial from the last one's momentum and masses, with the film law standing in for how the friction changes with the places (Newton, no flow solve)"""
        Y, fr = s.Y, s.fr; mu = s.F.mu; L = lambda z: mu*Y.mean(s.q, z); b = s.S@vf; Lq = L(q); W = lambda z: (z-s.q).ravel(); S = s.S
        for k in range(40):
            z = full(p); r = S@W(z)[fr]/dt+((L(z)-Lq)@W(z))[fr]-b; J = S/dt-Lq[np.ix_(fr, fr)]+mu*Y.table(z)[np.ix_(fr, fr)]; d = -np.linalg.solve(J, r); g = gaps(s.F, z); e = d
            for _ in range(60):
                if (gaps(s.F, full(p+e)) > .1*g).all(): break
                e = e/2
            p = p+e
            if (abs(gaps(s.F, full(p))-g) < 1e-5*g).all() and abs(e).max() < 1e-8: break
        return p
    def balance(s, dt, t1, most=25):
        """R16 with addendum 5: one run at trial places P_1; the miss = P_1 - P_0 - dt x (speeds in x_1); the next move from the misses (Broyden, slope 1 at the start). Two answers possible (a step that curves by over a gap): not settled."""
        F, fr = s.F, s.fr; q0 = s.q.ravel(); g0 = gaps(F, s.q); zf = F.told[fr]; full = lambda p: put(q0 if s.pose is None else np.ravel(s.pose(t1)), fr, p).reshape(-1, 3)
        def cutback(p, dp):                                                  # no crossing, no trial that takes over nine tenths of a gap
            k = 1.
            while (gaps(F, full(p+k*dp)) < .1*g).any():
                k /= 2
                if k < 1e-9: raise NotSettled('no move without crossing, gap %.2e' % g.min())
            return k*dp
        g = g0; p = q0[fr]+cutback(q0[fr], dt*s.v.ravel()[fr]); B = np.eye(len(fr)); miss = None; E = np.zeros_like(B); s.trace = []
        for n in range(1, most+1):
            q = full(p); v = ((q.ravel()-q0)/dt).reshape(-1, 3); o = s.step(dt, q, v); vf = o['x'][zf]; m = p-q0[fr]-dt*vf
            if miss is not None: d = p-pold; y = B@(m-miss); B = B+np.outer(d-y, d@B)/(d@y)       # the inverse slope
            if o['slope'] is not None:                                     # slope of stage 2 known; what it leaves out (stage 1) learnt from the misses
                J = o['slope']
                if miss is not None and n > 1 and s.learn and (dg < .3*g).all(): E = E+np.outer(m-miss-(J+E)@d, d)/(d@d)
                dp = -np.linalg.solve(J+E, m)
            else: dp = -B@m
            if o['slope'] is not None and s.inner: dp = s.ahead(q, vf, dt, p, full)-p
            g = gaps(F, q); s.trace.append('%.2e/%.0e' % (g.min(), abs(dp).max())); s.talk and print('   trial', n, s.trace[-1], 'miss', np.array2string(m, precision=2), flush=True); dg = abs(gaps(F, full(p+dp))-g) if abs(dp).max() < 1 else np.full(len(g), 9.); way = max(abs(p-q0[fr]).max(), 1e-12)
            if abs(dp).max() < s.tol*way and (dg < s.gtol*g).all():
                h = 1e-6; op = (gaps(F, s.q+h*v)-gaps(F, s.q-h*v))/(2*h); c = g-g0-dt*op
                if s.curve and (c > g0).any(): raise NotSettled('the step curves by %.2e over a gap of %.2e' % (c[c > g0].max(), g0[c > g0].min()))
                return q, put(s.rate(t1).ravel() if s.rate else np.zeros(3*s.nb), fr, vf).reshape(-1, 3), o, n
            pold, miss = p, m; p = p+(dp if o['slope'] is not None and s.inner and (gaps(F, full(p+dp)) > 0).all() else cutback(p, dp))
        raise NotSettled('next move %.1e of the way, gap %.2e, after %d trials' % (abs(dp).max()/way, g.min(), most))
def put(a, i, v): a = np.array(a, float).ravel().copy(); a[i] = v; return a
class Crossed(Stop): pass
class NotSettled(Stop): pass
def gaps(F, q):
    """the least gap of every pair: body to wall, body to body; negative: they cross"""
    q = np.reshape(q, (-1, 3)); W, H = F.K[0][2]; P = []; o = []
    for b in range(1, F.nb): c, z = np.cos(q[b-1, 2]), np.sin(q[b-1, 2]); P.append(F.K[b]@np.array([[c, z], [-z, c]])+q[b-1, :2] if len(F.K[b]) else q[b-1:b, :2])
    def dist(x, b):                                                       # signed distance of points to outline b, negative inside
        if F.circ[b]: return np.hypot(*(x-q[b-1, :2]).T)-F.circ[b]
        A = P[b-1]; e = np.roll(A, -1, 0)-A; r = x[:, None]-A; t = np.clip((r*e).sum(2)/(e*e).sum(1), 0, 1); d = np.hypot(*np.moveaxis(r-t[..., None]*e, 2, 0)).min(1); inn = (e[:, 0]*r[..., 1]-e[:, 1]*r[..., 0] > 0).all(1); return np.where(inn, -d, d)
    for b in range(1, F.nb):
        x = P[b-1]; o += list(np.array([x[:, 0].min(), W-x[:, 0].max(), x[:, 1].min(), H-x[:, 1].max()])-F.circ[b])
        for c in range(1, b): o.append(min(dist(x, c).min()-F.circ[b], dist(P[c-1], b).min()-F.circ[c]))
    return np.array(o)
def crossed(F, q):
    g = gaps(F, q)
    if len(g) and g.min() <= 0: raise Crossed('skins cross: gap %.2e' % g.min())
