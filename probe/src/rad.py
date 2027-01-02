"""rad.py: one step = one unsymmetric solve. Carrying and friction together (Radau, dG(1)): x(s) = a + s (b - a), s in [0, 1] over the step, with a jump from the last amounts to a.
start: what a holds on a told skin: 2 = the told way over the step / dt is the mean of a and b (the form), 0 = the speed at the step's start, 1 = Radau's own points.
end: 1 = the films' part of the force at the step's end is read at the end place, by the closed law.
film: 1 = the bodies' own friction is its mean over the way of the step, by the closed film law less the law at the two inner places (default: where bodies are free)."""
import time, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import form as fo, step as st
from step import Stop, q2, gaps, put, NotSettled, Crossed

class Pair:
    """the unsymmetric solve, direct, refined until the remainder is rounding (kept of the load's size: first, last)"""
    def __init__(s, A, hold):
        n = A.shape[0]; fr = np.ones(n, bool); fr[hold] = False; s.fr = np.flatnonzero(fr); s.hold = hold; s.A = A.tocsr(); s.R = s.A[s.fr]; s.Q = s.R[:, s.fr].tocsr(); s.Q.sort_indices(); s.Q.eliminate_zeros(); s.s = PyPardisoSolver(mtype=11); s.s.set_iparm(8, 2)
        try: s.s.factorize(s.Q)
        except Exception as e: s.free(); raise Stop('pivot: '+str(e)[:80])
        s.bent = int(s.s.get_iparm(14))                                    # pivots the solver had to change: the refinement must mend them
    def __call__(s, load, val, most=4):
        x = np.zeros(len(load)); x[s.hold] = val; err = []; best = None
        for k in range(most+1):
            r = load[s.fr]-s.R@x
            if not k: big = max(np.linalg.norm(r), 1e-300)
            err.append(float(np.linalg.norm(r)/big))
            if not np.isfinite(err[-1]): break
            if best is None or err[-1] < best[0]: best = (err[-1], x.copy())
            if err[-1] < 1e-12 or k == most or (k > 1 and err[-1] > .3*err[-2]): break
            x = x.copy(); x[s.fr] += np.ravel(s.s.solve(s.Q, r))
        if best is None or not np.isfinite(best[1]).all() or len(err) < 2 and big > 1e-250: raise Stop('not finite')
        x = best[1]; return x, (s.A@x-load)[s.hold], err[min(1, len(err)-1)], best[0]
    def free(s): s.s.free_memory(everything=True)

def evenway(F, q0, q1, s, free):
    """free bodies at the part s of the step: the places whose gaps are nearest, each on its own scale, to the even way from the start gap to the end gap; turning even"""
    P = q0+s*(q1-q0)
    if not len(free): return P
    g0, g1 = gaps(F, q0), gaps(F, q1); g = g0+s*(g1-g0); ix = [(b, k) for b in free for k in (0, 1)]; err = lambda P: (gaps(F, P)-g)/g; e = err(P)
    for it in range(30):
        J = np.zeros((len(g), len(ix)))
        for i, (b, k) in enumerate(ix): h = min(1e-7, 1e-3*g.min()); A = P.copy(); A[b, k] += h; B = P.copy(); B[b, k] -= h; J[:, i] = (err(A)-err(B))/(2*h)
        d = -np.linalg.lstsq(J, e, rcond=1e-12)[0]; t = 1.
        while t > 1e-6:
            Q = P.copy(); [Q.__setitem__((b, k), Q[b, k]+t*d[i]) for i, (b, k) in enumerate(ix)]; f = err(Q)
            if (f > -1).all() and f@f <= e@e*(1+1e-12): break
            t /= 2
        else: break
        P, e = Q, f
        if abs(t*d).max() < 1e-13+1e-9*g.min(): break
    return P
def evenrate(F, q0, q1, s, free):
    h = 1e-4; return (evenway(F, q0, q1, s+h, free)-evenway(F, q0, q1, s-h, free))/(2*h)

class March(st.March):
    def __init__(s, F, q0, pose=None, rate=None, push_mean=None, free=(), passes=2, start=2, film=-1, end=1, first=2, plant='', alarm=True, skew=True, points=None, log=print, way='even', even=1, turn=1, inside=0, moment=1, cut=0., deepest=8, film1=0, foresight=1):
        s.foresight = foresight; s.even, s.turn, s.inside, s.moment = even, turn, inside, moment      # R11FEW: 0 leaves a rule out. moment: the outer push by two moments (24), else its mean alone; even: gaps run evenly (21); turn: the mean is read in the way's mean direction (23); film=0 (22 and 23): friction at the two inner places only. inside=1: the cut looks at the gaps at the inner places too
        s.way, s.cut, s.deepest, s.todo, s.until = way, float(cut), int(deepest), [], 0.; film = 1 if film1 else film
        s.fol = s.B = None; s.start, s.plant, s.ab, s.first, s.end_, s.film = start, plant, None, first, end, (1 if len(free) else 0) if film < 0 else film; super().__init__(F, q0, pose, rate, push_mean, free, passes=passes, alarm=alarm, skew=skew, points=points, log=log)
        s.law = law(F); s.iv = np.array([1/(F.mass[b, 0]+F.rho*np.pi*s.law.L.R[b]**2) if b in s.free else 0. for b in range(s.nb)]) if way == 'push' else None
    def told(s, dt):
        """what a and b hold of the told speeds, and the told bodies' places and speeds at a part z of the step"""
        t0, t1 = s.t, s.t+dt; z0 = np.zeros_like(s.q)
        if s.pose is None: return z0.ravel(), z0.ravel(), lambda z: (s.q.copy(), z0.copy())
        b = np.array(s.rate(t1), float); p0, p1 = np.array(s.pose(t0), float), np.array(s.pose(t1), float)
        if s.start == 2: a = 2*(p1-p0)/dt-b; return a.ravel(), b.ravel(), lambda z: (p0+dt*(z*a+z*z/2*(b-a)), a+z*(b-a))
        a = np.array(s.v, float) if s.start == 0 else (3*np.array(s.rate(t0+dt/3))-b)/2; return a.ravel(), b.ravel(), lambda z: (np.array(s.pose(t0+z*dt), float), np.array(s.rate(t0+z*dt), float))
    def pair(s, Ms, Ks, S2, M0, M1, dt, add=None):
        Mb = (Ms[0]+Ms[1])/2; A = M0/2; B = Mb/2; C = -Mb/2; D = M1/2
        for i, (S, K, z) in enumerate(zip(S2, Ks, q2)):
            G = S+K if add is None else S+K+add[i]; L = S if s.plant == 'lowK' else G; A = A+dt/2*(1-z)**2*G; B = B+dt/2*z*(1-z)*G; C = C+dt/2*z*(1-z)*L; D = D+dt/2*z*z*L
        return sp.bmat([[A, B], [C, D]], 'csr')
    def both(s, q, v, c):
        """mass, friction and carrying of one inner place, one visit"""
        F = s.F; st.crossed(F, q); g = F.place(q, v); pc = F.pieces(g); s.area(pc); M, K, N = F.sums(g, pc, 7, c); Mw, Kw = F.weakm(g); M = M+F.solids(); return (g, pc), M+F.eps*Mw, K+F.eps*Kw, K, N
    def area(s, pc):
        F = s.F; e = pc[1].sum()-F.area+sum(F.solid)
        if abs(e) > 1e-9*F.area: raise Stop('area of the weights off by %.1e' % e)
    def wind(s, a, b, z, v, fol=None):
        """the carrying flow: the line's own amounts at z, every body's speeds those of its grid; where the two differ (free bodies) the constants follow, by the friction at z of the trial before"""
        F = s.F; c = a+z*(b-a); e = np.ravel(v)-c[F.told]; c[F.told] = np.ravel(v)
        if fol is not None: c[F.zc[F.zc >= 0]] -= fol@e
        return c
    def step(s, dt, q1=None, line=None):
        """one step; q1: trial end places (free bodies); line: the amounts (a, b) that carry, else the last step's line carried on. Changes nothing kept."""
        F = s.F; told = F.told; n = F.n; t0 = s.t; free = s.free; va, vb, at = s.told(dt); stb = np.ones(3*s.nb, bool); stb[s.fr] = False; tb = np.flatnonzero(stb); geo = []
        if q1 is None: q1 = s.pose(t0+dt)
        if line is not None: a, b = line; passes = 1
        elif s.ab is None: a, b = s.x, s.x; passes = max(s.passes, s.first)
        else: a0, b0, d0 = s.ab; a, b = b0, b0+(b0-a0)*dt/d0; passes = max(s.passes, s.first if s.jumped() else 1)
        places = []; S2 = []; skew = lambda N: (N-N.T)/2 if s.skew else N
        for z in q2:
            q, v = at(z)
            if len(free) and not s.even: q[free] = (s.q+z*(q1-s.q))[free]; v[free] = (q1-s.q)[free]/dt
            elif len(free): q[free] = evenway(F, s.q, q1, z, free)[free]; v[free] = evenrate(F, s.q, q1, z, free)[free]/dt
            places.append((q, v)); g, Mt, K, Ko, N = s.both(q, v, s.wind(a, b, z, v, None if s.fol is None else s.fol[len(geo)])); geo.append([g, Mt, K, Ko]); S2.append(skew(N))
        if len(free): zz = F.zc[F.zc >= 0]; s.fol = [np.linalg.solve(k[zz][:, zz].toarray(), k[zz][:, told].toarray()) for k in (g[2] for g in geo)]       # for the next trial: how each body's constant follows a change of the speeds (least friction)
        g1, M1, M1o, _, _ = s.mats(q1, None, 1); x0 = s.x; M0 = s.M0; hold = told[tb]; hold = np.concatenate([hold, hold+n]); L = np.concatenate([M0@x0, np.zeros(n)]); fa = np.zeros(3*s.nb); fb = np.zeros(3*s.nb)
        if len(free):                                                                     # the outer push: its two moments over the step, from the means of its halves
            m1, m2 = np.ravel(s.push(t0, t0+dt/2)), np.ravel(s.push(t0+dt/2, t0+dt)); m = (m1+m2)/2; k = 2*(m2-m1)*s.moment; fa[s.fr] = (dt*(m/2-k/12))[s.fr]; fb[s.fr] = (dt*(m/2+k/12))[s.fr]; L[told] += fa; L[told+n] += fb
        add = None; E = None
        if s.film: R = s.law.mean(s.q, q1, s.way, s.v, dt, s.iv) if s.turn else s.plain_mean(q1); E = sp.csr_matrix((np.ones(len(told)), (told, np.arange(len(told)))), shape=(n, len(told))); add = [E@sp.csr_matrix(R-s.law(q))@E.T for q, _ in places]
        gone = []; held = np.concatenate([va[tb], vb[tb]])
        for k in range(passes):
            if k: S2 = [skew(F.sums(*g[0], 4, s.wind(a, b, z, v, None if s.fol is None else s.fol[i]))[2]) for i, (g, z, (q, v)) in enumerate(zip(geo, q2, places))]
            P = Pair(s.pair([g[1] for g in geo], [g[2] for g in geo], S2, M0, M1, dt, add), hold); y, r, e0, e1 = P(L, held); P.free(); bent = P.bent; gone.append(float(np.sqrt(max((y[n:]-b)@(M1@(y[n:]-b)), 0)/max(y[n:]@(M1@y[n:]), 1e-300)))); a, b = y[:n], y[n:]
        ra, rb = np.zeros(3*s.nb), np.zeros(3*s.nb); m = len(tb); ra[tb], rb[tb] = r[:m], r[m:]; ex = lambda M, u: .5*float(u@(M@u)); xs = [a+z*(b-a) for z in q2]; own = dt/2*sum(float(x@(A@x)) for x, A in zip(xs, add)) if s.film else 0.
        info = dict(energy=ex(M1o, b), weak=ex(M1, b)-ex(M1o, b), loss=dt/2*sum(float(x@(g[3]@x)) for x, g in zip(xs, geo))+own, work=float(ra@va+rb@vb)+float(fa@a[told]+fb@b[told])); full = dt/2*sum(float(x@(g[2]@x)) for x, g in zip(xs, geo))+own; info['weak_loss'] = full-info['loss']
        info.update(book1=ex(M1, b)-ex(M0, x0)+ex(M0, a-x0)+full-info['work'], book2=0., lost_by_step=ex(M0, a-x0), law_loss=own, rest_first=e0, rest=e1, pivots_changed=bent, change=gone, thrown_start=ra.tolist(), thrown_end=rb.tolist())
        if not np.isfinite([v for v in info.values() if np.ndim(v) == 0]).all(): raise Stop('energy not finite')
        if e1 > 1e-9: s.log('LOUD t %.4f: the solve leaves %.1e of its load' % (t0+dt, e1))
        dE = info['energy']+info['weak']-ex(M0, x0); turn = max(abs(info['work']), full, 1e-300)
        if dE+full-info['work'] > 1e-6*turn: s.log('RISE t %.4f: the ordinary energy is %.1e of the turnover above the work' % (t0+dt, (dE+full-info['work'])/turn))
        f = (4*rb+(2 if s.plant == 'sign' else -2)*ra)/dt; p = (ra+rb)/dt
        info['force_line'] = f.tolist()
        if s.end_ and not len(free): l = (1-q2[0])/(q2[1]-q2[0]); g = [s.law(q)@np.ravel(v) for q, v in places]; f = f+s.law(np.array(q1, float))@vb-l*g[1]-(1-l)*g[0]       # the films' part read at the end place, not on the straight line through its two inner values
        if len(free): m = np.ravel(F.mass); dv = b[told]-x0[told]; p[s.fr] = ((fa+fb-m*dv)/dt)[s.fr]; f[s.fr] = p[s.fr]
        info.update(force=f, push=p, x=b, a=a, b=b, M1=M1, g1=g1, mid=(a+b)[told]/2, points=len(g1[1][1]), pieces=len(g1[1][3])); return info
    def plain_mean(s, q1):
        """R11FEW, rule 22 without 23: the friction's mean from three places of the even way (start, one between, end; exact for the powers 0, -1/2, -3/2 of the gap that changes most), each read as it stands"""
        g0, g1 = gaps(s.F, s.q), gaps(s.F, q1); k = abs(np.log(g0/g1)).argmax(); q = g0[k]/g1[k]; r = np.sqrt(q); u, w = .5, np.array([1, 4, 1])/6
        if abs(q-1) > 1e-3: g = np.array([q, r, 1.]); u, w = (q-r)/(q-1), np.linalg.solve(np.stack([g**0, g**-.5, g**-1.5]), [1., 2/(r+1), 2/(r*(r+1))])
        p = evenway(s.F, s.q, q1, u, s.free) if s.even else s.q+u*(q1-s.q)
        if (gaps(s.F, p) <= 0).any(): raise Crossed('the middle place of a straight way crosses')
        return sum(c*s.law(p) for c, p in zip(w, (s.q, p, np.array(q1, float))))
    def jumped(s):
        """does this step follow or hold a named jump of a told speed?"""
        return any(s.t-1e-9 <= j < s.t+s.dt-1e-9 for j in getattr(s.rate, 'jumps', [])) if s.rate else False
    def ratio(s, q1):
        a = gaps(s.F, s.q); out = 1.
        for z in (*q2, 1.) if s.inside else (1.,): b = gaps(s.F, evenway(s.F, s.q, q1, z, s.free) if s.even else s.q+z*(q1-s.q)); out = max(out, float(np.maximum(a/b, b/a).max()))
        return out
    def foresee(s, dt):
        """R11CAT, saves work only: the largest gap ratio of this step if each gap ran by its start rate and its film's own strength (bodies' masses and displaced water, no push from outside)"""
        L = s.law.L; C = s.q; V = s.v; m = s.F.mass[:, 0]+s.F.rho*np.pi*np.array(L.R)**2; out = 1.; prs = []
        for i in range(L.n):
            for j in range(i): r = C[i, :2]-C[j, :2]; d = np.hypot(*r); prs.append((d-L.R[i]-L.R[j], r@(V[i, :2]-V[j, :2])/d, L.R[i]*L.R[j]/(L.R[i]+L.R[j]), 1/(1/m[i]+1/m[j])))
            for u, e in (((-1., 0), 0), ((1., 0), L.L[0]), ((0, -1.), 0), ((0, 1.), L.L[1])): prs.append((e-C[i, :2]@np.array(u)-L.R[i], -np.array(u)@V[i, :2], L.R[i], m[i]))
        for g, v, Re, mr in prs:
            if v >= 0: continue
            b = s.law.mu*6*np.pi*2**.5*Re**1.5/mr; lo, hi = (g**-.5-v/b)**-2, g            # the film stops it at lo; time to a gap x: integral of dg / rate
            tm = lambda x: s.fall(g, x, v, b)
            if g+dt*v > g/s.cut: continue
            x = g/s.cut
            if x > lo and tm(x) < dt: out = max(out, 2*s.cut)
        return out
    def fall(s, g, x, v, b):
        y0, y1 = g**-.5, x**-.5; L = np.log1p(b*(y1-y0)/v); X, W = np.polynomial.legendre.leggauss(40); l = L*(1+X)/2; y = y0+v*np.expm1(l)/b; return float(-2/b*L*(W/2@y**-3))
    def advance(s, dt):
        """one step of the run. Pieces still to do stand in s.todo (length, halvings, cuts), so a run can be stopped between two of them (s.until: clock time) and carried on."""
        if not s.todo: s.todo = [(dt, 0, 0)]
        while s.todo:
            h = s.piece(*s.todo.pop(0))
            if s.until and time.time() > s.until and s.todo: break
        return h
    def piece(s, dt, deep, cuts):
        t1 = s.t+dt; w = time.time(); s.dt = dt
        def split(k, deep, cuts, why): s.log('%s at t %.6f, step %g: %s' % ('CUT' if k == 4 else 'HALVED', s.t, dt, why)); s.todo = [(dt/k, deep, cuts)]*k+s.todo
        if len(s.free):
            if s.cut and s.foresight and s.law.round and cuts < s.deepest and s.foresee(dt) > s.cut: return split(4, deep, cuts+1, 'foreseen')
            try:
                try: q1, o, trials = s.balance(dt, t1)
                except (NotSettled, Crossed):
                    if s.B is None: raise
                    s.B = None; q1, o, trials = s.balance(dt, t1)                  # the last step's slope misled: once more from slope 1
            except (NotSettled, Crossed) as e:
                if deep == 4: raise Stop('after four halvings: '+str(e))
                return split(2, deep+1, cuts, e)
            if s.cut and cuts < s.deepest and s.ratio(q1) > s.cut: return split(4, deep, cuts+1, 'gap ratio %.1f after %d trials' % (s.ratio(q1), trials))
            v1 = put(s.rate(t1) if s.rate else np.zeros(3*s.nb), s.fr, o['b'][s.F.told][s.fr]).reshape(-1, 3)
        else: q1, v1 = s.pose(t1), s.rate(t1); o = s.step(dt); trials = 1
        if s.alarm: s.look(o, dt, t1)
        missed = 0.
        if len(s.free): g9 = gaps(s.F, q1); missed = float((abs(gaps(s.F, put(s.q if s.pose is None else np.ravel(s.pose(t1)), s.fr, s.q.ravel()[s.fr]+dt*o['mid'][s.fr]).reshape(-1, 3))-g9)/np.minimum(g9, gaps(s.F, s.q))).max())      # ALARM (R11CAT): the gap by the step's own mean speed against the gap it stands at, over the smaller of the step's two gaps (launches up to r11cat-10 had it over the end gap: a bounce then reads 1)
        s.ab = (o['a'], o['b'], dt); s.x, s.M0 = o['x'], o['M1']; s.q, s.v, s.t, s.k = np.array(q1, float), np.array(v1, float), t1, s.k+1
        h = {k: v for k, v in o.items() if k not in ('x', 'a', 'b', 'M1', 'g1', 'mid')}; h['force'] = h['force'].reshape(-1, 3); h['push'] = h['push'].reshape(-1, 3); h.update(miss=missed, t=t1, q=s.q, v=s.v, trials=trials, step=dt, flow=[] if s.points is None else s.F.flow(o['g1'][0], o['x'], s.points).tolist(), gap=float(gaps(s.F, s.q).min()), wall=time.time()-w); s.hist.append(h); return h
    def look(s, o, dt, t1):
        """a check only: the friction at the step's end summed again with finer pieces"""
        c, pc = o['g1']; al, wa = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x'], True); o['water_energy'], o['water_loss'] = wa[0]/2, wa[1]*dt; base = s.F.sums(c, pc, 8, o['x']); o['alarm'] = al[1]/max(base[1], 1e-300)-1; abs(o['alarm']) > 1e-3 and s.log('ALARM t %.4f: friction summed again differs by %.2e' % (t1, o['alarm']))
    def balance(s, dt, t1, most=25):
        """free bodies: the end places that the step's own mean speed (a + b) / 2 leads to. Broyden, first slope 1, then the last step's. Each trial is carried by the flow of the trial before, so the settled step carries itself."""
        F, fr = s.F, s.fr; q0 = s.q.ravel(); g0 = gaps(F, s.q); zf = F.told[fr]; full = lambda p: put(q0 if s.pose is None else np.ravel(s.pose(t1)), fr, p).reshape(-1, 3)
        def cutback(p, dp):
            k = 1.
            while (gaps(F, full(p+k*dp)) < .1*g).any():
                k /= 2
                if k < 1e-9: raise NotSettled('no move without crossing, gap %.2e' % g.min())
            return k*dp
        g = g0; u = s.v.ravel()[fr] if s.ab is None else (s.ab[1]+(s.ab[1]-s.ab[0])*dt/s.ab[2]/2)[zf]; p = q0[fr]+cutback(q0[fr], dt*u); B = np.eye(len(fr)) if s.B is None or s.B[0] != dt else s.B[1].copy(); s.fol = None; miss = None; line = None; best = (9., 0, None, None, 0.)
        for n in range(1, most+1):
            q = full(p); o = s.step(dt, q, line); m = p-q0[fr]-dt*o['mid'][fr]; line = (o['a'], o['b'])
            if miss is not None: d = p-pold; y = B@(m-miss); B = B+np.outer(d-y, d@B)/(d@y)
            dp = -B@m; g = gaps(F, q); dg = abs(gaps(F, full(p+dp))-g) if abs(dp).max() < 1 else np.full(len(g), 9.); way = max(abs(p-q0[fr]).max(), 1e-12)
            far = max(way, dt*np.sqrt(2*o['energy']/(F.rho*F.area))); off = abs(m).max()/far                                      # far: the way, or the water's (root mean square speed x dt) if longer
            if abs(dp).max() < 1e-7*way and (dg < 1e-6*g).all() and n > 1 and o['change'][-1] < 1e-6 and off < 1e-3: s.B = (dt, B); return q, o, n
            e = max(abs(dp).max()/far, 1e-1*(dg/g).max(), off)                   # the move alone can be small because the slope is steep: the miss itself counts too
            if n > 1 and e < .5*best[0]: best = (e, n, q, o, g.min())
            if best[0] < 1e-3 and (n-best[1] >= 4 or n == most):                 # rounding: touching bodies' films hold 1e9 times the rest, and no trial comes nearer
                s.log('NOISE t %.5f: settled to %.1e of the way only, gap %.2e' % (t1, best[0], best[4])); s.B = None; return best[2], best[3], n
            pold, miss = p, m; p = p+cutback(p, dp)
        raise NotSettled('next move %.1e, miss %.1e of the way, gap %.2e, after %d trials' % (abs(dp).max()/way, off, g.min(), most))

class law:
    """the closed film law of every pair and wall at viscosity mu, its mean over a step with every gap running evenly"""
    def __init__(s, F):
        s.mu = F.mu; s.room = tuple(F.K[0][2]); s.b = F.body[1:]; s.round = all('R' in b for b in s.b)
        if s.round: import film as fi; s.fi = fi; s.L = fi.Law([b['R'] for b in s.b], s.room)
        else: import outline as ou; s.ou = ou
    def __call__(s, q): return s.mu*(s.L(q) if s.round else s.ou.table(s.b, s.room, q))
    def mean(s, q0, q1, way='even', v0=None, dt=None, iv=None):
        if way != 'even' and not s.round: raise Stop('the film way is written for round bodies')
        return s(q1)+s.mu*((s.fi.swg(s.L, q0, q1) if way == 'even' else s.fi.swg(s.L, q0, q1, None, np.reshape(v0, (-1, 3)), dt, way == 'rev', iv if way == 'push' else None, s.mu)) if s.round else s.ou.swing(s.b, s.room, q0, q1))
