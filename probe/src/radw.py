"""radw.py: RAD (two places) with a WATCH: the finished step summed once more at four places. From
radq.py: R11TIE's TEST copy of rad.py, told bodies only, not an entrant: the sums in time at Q Gauss places (key tq) for two.
rad.py: one step = one unsymmetric solve. Carrying and friction together (Radau, dG(1)): x(s) = a + s (b - a), s in [0, 1] over the step, with a jump from the last amounts to a.
start: what a holds on a told skin: 2 = the told way over the step / dt is the mean of a and b (the form), 0 = the speed at the step's start, 1 = Radau's own points.
end: 1 = the films' part of the force at the step's end is read at the end place, by the closed law.
film: 1 = the bodies' own friction is its mean over the way of the step, by the closed film law less the law at the two inner places (default: where bodies are free)."""
import time, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import form as fo, step as st
from step import Stop, gaps, put, NotSettled, Crossed
import os; _z, _w = np.polynomial.legendre.leggauss(int(2)); q2, w2 = tuple((1+_z)/2), tuple(_w/2)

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

_z, _w = np.polynomial.legendre.leggauss(4); q4, w4 = tuple((1+_z)/2), tuple(_w/2)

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
    def __init__(s, F, q0, pose=None, rate=None, push_mean=None, free=(), passes=2, start=2, film=-1, end=1, first=2, plant='', alarm=True, skew=True, points=None, log=print, watch=0., every=1):
        s.fol = s.B = None; s.watch, s.every, s.nth = float(watch), int(every), 0; s.start, s.plant, s.ab, s.first, s.end_, s.film = start, plant, None, first, end, (1 if len(free) else 0) if film < 0 else film; super().__init__(F, q0, pose, rate, push_mean, free, passes=passes, alarm=alarm, skew=skew, points=points, log=log)
        s.law = law(F)
    def told(s, dt):
        """what a and b hold of the told speeds, and the told bodies' places and speeds at a part z of the step"""
        t0, t1 = s.t, s.t+dt; z0 = np.zeros_like(s.q)
        if s.pose is None: return z0.ravel(), z0.ravel(), lambda z: (s.q.copy(), z0.copy())
        b = np.array(s.rate(t1), float); p0, p1 = np.array(s.pose(t0), float), np.array(s.pose(t1), float)
        if s.start == 2: a = 2*(p1-p0)/dt-b; return a.ravel(), b.ravel(), lambda z: (p0+dt*(z*a+z*z/2*(b-a)), a+z*(b-a))
        a = np.array(s.v, float) if s.start == 0 else (3*np.array(s.rate(t0+dt/3))-b)/2; return a.ravel(), b.ravel(), lambda z: (np.array(s.pose(t0+z*dt), float), np.array(s.rate(t0+z*dt), float))
    def pair(s, Ms, Ks, S2, M0, M1, dt, add=None, q2=q2, w2=w2):
        Mb = sum(w*m for w, m in zip(w2, Ms)); A = M0/2; B = Mb/2; C = -Mb/2; D = M1/2
        for i, (S, K, z, w) in enumerate(zip(S2, Ks, q2, w2)):
            G = S+K if add is None else S+K+add[i]; L = S if s.plant == 'lowK' else G; A = A+dt*w*(1-z)**2*G; B = B+dt*w*z*(1-z)*G; C = C+dt*w*z*(1-z)*L; D = D+dt*w*z*z*L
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
            if len(free): q[free] = evenway(F, s.q, q1, z, free)[free]; v[free] = evenrate(F, s.q, q1, z, free)[free]/dt
            places.append((q, v)); g, Mt, K, Ko, N = s.both(q, v, s.wind(a, b, z, v, None if s.fol is None else s.fol[len(geo)])); geo.append([g, Mt, K, Ko]); S2.append(skew(N))
        if len(free): zz = F.zc[F.zc >= 0]; s.fol = [np.linalg.solve(k[zz][:, zz].toarray(), k[zz][:, told].toarray()) for k in (g[2] for g in geo)]       # for the next trial: how each body's constant follows a change of the speeds (least friction)
        g1, M1, M1o, _, _ = s.mats(q1, None, 1); x0 = s.x; M0 = s.M0; hold = told[tb]; hold = np.concatenate([hold, hold+n]); L = np.concatenate([M0@x0, np.zeros(n)]); assert not len(free); fa = np.zeros(3*s.nb); fb = np.zeros(3*s.nb)
        if len(free):                                                                     # the outer push: its two moments over the step, from the means of its halves
            m1, m2 = np.ravel(s.push(t0, t0+dt/2)), np.ravel(s.push(t0+dt/2, t0+dt)); m = (m1+m2)/2; k = 2*(m2-m1); fa[s.fr] = (dt*(m/2-k/12))[s.fr]; fb[s.fr] = (dt*(m/2+k/12))[s.fr]; L[told] += fa; L[told+n] += fb
        add = None; E = None
        if s.film: R = s.law.mean(s.q, q1); E = sp.csr_matrix((np.ones(len(told)), (told, np.arange(len(told)))), shape=(n, len(told))); add = [E@sp.csr_matrix(R-s.law(q))@E.T for q, _ in places]
        gone = []; held = np.concatenate([va[tb], vb[tb]])
        for k in range(passes):
            if k: S2 = [skew(F.sums(*g[0], 4, s.wind(a, b, z, v, None if s.fol is None else s.fol[i]))[2]) for i, (g, z, (q, v)) in enumerate(zip(geo, q2, places))]
            P = Pair(s.pair([g[1] for g in geo], [g[2] for g in geo], S2, M0, M1, dt, add), hold); y, r, e0, e1 = P(L, held); k == passes-1 or P.free(); bent = P.bent; gone.append(float(np.sqrt(max((y[n:]-b)@(M1@(y[n:]-b)), 0)/max(y[n:]@(M1@y[n:]), 1e-300)))); a, b = y[:n], y[n:]
        said = s.look4(P, L, a, b, y, r, M0, M1, dt, at, tb, places, skew) if t0+dt > s.watch-1e-9 and s.nth % s.every == 0 else None; s.nth += t0+dt > s.watch-1e-9; P.free()
        ra, rb = np.zeros(3*s.nb), np.zeros(3*s.nb); m = len(tb); ra[tb], rb[tb] = r[:m], r[m:]; ex = lambda M, u: .5*float(u@(M@u)); xs = [a+z*(b-a) for z in q2]; own = dt*sum(w*float(x@(A@x)) for x, A, w in zip(xs, add, w2)) if s.film else 0.
        info = dict(energy=ex(M1o, b), weak=ex(M1, b)-ex(M1o, b), loss=dt*sum(w*float(x@(g[3]@x)) for x, g, w in zip(xs, geo, w2))+own, work=float(ra@va+rb@vb)+float(fa@a[told]+fb@b[told])); full = dt*sum(w*float(x@(g[2]@x)) for x, g, w in zip(xs, geo, w2))+own; info['weak_loss'] = full-info['loss']
        info.update(book1=ex(M1, b)-ex(M0, x0)+ex(M0, a-x0)+full-info['work'], book2=0., lost_by_step=ex(M0, a-x0), law_loss=own, rest_first=e0, rest=e1, pivots_changed=bent, change=gone, thrown_start=ra.tolist(), thrown_end=rb.tolist())
        if not np.isfinite([v for v in info.values() if np.ndim(v) == 0]).all(): raise Stop('energy not finite')
        if e1 > 1e-9: s.log('LOUD t %.4f: the solve leaves %.1e of its load' % (t0+dt, e1))
        dE = info['energy']+info['weak']-ex(M0, x0); turn = max(abs(info['work']), full, 1e-300)
        if dE+full-info['work'] > 1e-6*turn: s.log('RISE t %.4f: the ordinary energy is %.1e of the turnover above the work' % (t0+dt, (dE+full-info['work'])/turn))
        f = (4*rb+(2 if s.plant == 'sign' else -2)*ra)/dt; p = (ra+rb)/dt
        info['force_line'] = f.tolist()
        if s.end_ and not len(free): g = [s.law(q)@np.ravel(v) for q, v in places]; f = f+s.law(np.array(q1, float))@vb-sum(w*(6*z-2)*h for w, z, h in zip(w2, q2, g))       # the films' part read at the end place, not on the straight line through its two inner values
        if len(free): m = np.ravel(F.mass); dv = b[told]-x0[told]; p[s.fr] = ((fa+fb-m*dv)/dt)[s.fr]; f[s.fr] = p[s.fr]
        info.update(force=f, push=p, x=b, a=a, b=b, M1=M1, g1=g1, mid=(a+b)[told]/2, points=len(g1[1][1]), pieces=len(g1[1][3]), said=said); return info
    def look4(s, P, L, a, b, y, r, M0, M1, dt, at, tb, places, skew):
        """what four places say of the finished step: change of the end force and of the mean push, way 1 (at the told skins) and way 2 (one more back-solve)"""
        assert not len(s.free); w = time.time(); Ms, Ks, Ss, g = [], [], [], []
        for z in q4: q, v = at(z); _, Mt, K, _, N = s.both(q, v, s.wind(a, b, z, v)); Ms.append(Mt); Ks.append(K); Ss.append(skew(N)); g.append(s.law(q)@np.ravel(v))
        A = s.pair(Ms, Ks, Ss, M0, M1, dt, None, q4, w4).tocsr(); left = A@y-L; d1 = left[P.hold]-r; x = np.ravel(P.s.solve(P.Q, -left[P.fr])); d2 = d1+P.A[P.hold][:, P.fr]@x; b0 = -left[P.fr]; u = x.copy(); v0 = [float(np.linalg.norm(b0-P.Q@u)/max(np.linalg.norm(b0), 1e-300))]; [u.__iadd__(np.ravel(P.s.solve(P.Q, b0-P.Q@u))) for _ in range(3)]; v0.append(float(np.linalg.norm(b0-P.Q@u)/max(np.linalg.norm(b0), 1e-300))); d3 = d1+P.A[P.hold][:, P.fr]@u; m = len(tb); film = np.zeros(3*s.nb)
        if s.end_: film = sum(u*(6*z-2)*h for u, z, h in zip(w4, q4, g))-sum(u*(6*z-2)*(s.law(q)@np.ravel(v)) for u, z, (q, v) in zip(w2, q2, places))
        o = dict(sec=time.time()-w, left=v0)
        for k, d in (('1', d1), ('2', d2), ('3', d3)): e = np.zeros(3*s.nb); h = np.zeros(3*s.nb); e[tb] = d[:m]; h[tb] = d[m:]; o['end'+k] = ((4*h-2*e)/dt-film).tolist(); o['push'+k] = ((e+h)/dt).tolist()
        return o
    def jumped(s):
        """does this step follow or hold a named jump of a told speed?"""
        return any(s.t-1e-9 <= j < s.t+s.dt-1e-9 for j in getattr(s.rate, 'jumps', [])) if s.rate else False
    def advance(s, dt, deep=0):
        t1 = s.t+dt; w = time.time(); s.dt = dt
        if len(s.free):
            try:
                try: q1, o, trials = s.balance(dt, t1)
                except (NotSettled, Crossed):
                    if s.B is None: raise
                    s.B = None; q1, o, trials = s.balance(dt, t1)                  # the last step's slope misled: once more from slope 1
            except (NotSettled, Crossed) as e:
                if deep == 4: raise Stop('after four halvings: '+str(e))
                s.log('HALVED at t %.5f, step %g: %s' % (s.t, dt, e)); s.advance(dt/2, deep+1); return s.advance(dt/2, deep+1)
            v1 = put(s.rate(t1) if s.rate else np.zeros(3*s.nb), s.fr, o['b'][s.F.told][s.fr]).reshape(-1, 3)
        else: q1, v1 = s.pose(t1), s.rate(t1); o = s.step(dt); trials = 1
        if s.alarm: s.look(o, dt, t1)
        s.ab = (o['a'], o['b'], dt); s.x, s.M0 = o['x'], o['M1']; s.q, s.v, s.t, s.k = np.array(q1, float), np.array(v1, float), t1, s.k+1
        h = {k: v for k, v in o.items() if k not in ('x', 'a', 'b', 'M1', 'g1', 'mid')}; h['force'] = h['force'].reshape(-1, 3); h['push'] = h['push'].reshape(-1, 3); h.update(t=t1, q=s.q, v=s.v, trials=trials, step=dt, flow=[] if s.points is None else s.F.flow(o['g1'][0], o['x'], s.points).tolist(), gap=float(gaps(s.F, s.q).min()), wall=time.time()-w); s.hist.append(h); return h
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
    def mean(s, q0, q1): return s(q1)+s.mu*(s.fi.swg(s.L, q0, q1) if s.round else s.ou.swing(s.b, s.room, q0, q1))
