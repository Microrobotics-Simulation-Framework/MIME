"""rad.py: the step with friction inside the carrying stage (Radau, dG(1)): one unsymmetric solve for the start and end amounts a, b of the straight way x(s) = a + s (b - a)."""
import time, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import form as fo, step as st
from step import Stop, told_solve, q2, gaps, put, NotSettled, Crossed

def solve_pair(A, load, hold, val, most=4):
    """unsymmetric, direct, refined until the remainder is rounding. Returns x, leftovers of the held rows, the remainder before and after refining (of the load's size)"""
    n = A.shape[0]; fr = np.ones(n, bool); fr[hold] = False; fr = np.flatnonzero(fr); A = A.tocsr(); x = np.zeros(n); x[hold] = val; R = A[fr]; Q = R[:, fr].tocsr(); Q.sort_indices(); Q.eliminate_zeros(); s = PyPardisoSolver(mtype=11); s.set_iparm(8, 2)
    try: s.factorize(Q)
    except Exception as e: s.free_memory(everything=True); raise Stop('pivot: '+str(e)[:80])
    nz = int(s.get_iparm(18)); b = (load-A@x)[fr]; big = max(np.linalg.norm(b), 1e-300); err = []; best = None
    for k in range(most+1):
        r = (load-A@x)[fr]; err.append(float(np.linalg.norm(r)/big))
        if not np.isfinite(err[-1]): break
        if best is None or err[-1] < best[0]: best = (err[-1], x.copy())
        if err[-1] < 1e-13 or k == most or (k > 1 and err[-1] > .3*err[-2]): break
        x = x.copy(); x[fr] += np.ravel(s.solve(Q, r))
    s.free_memory(everything=True)
    if best is None or not np.isfinite(best[1]).all(): raise Stop('not finite')
    x = best[1]; return x, (A@x-load)[hold], err[1] if len(err) > 1 else err[0], best[0], nz

class March(st.March):
    def __init__(s, *a, start=0, plant='', **k): s.start, s.plant = start, plant; s.ab = None; super().__init__(*a, **k)
    def line(s, dt):
        """told speeds held by a and by b"""
        t0 = s.t; v1 = np.ravel(s.rate(t0+dt))
        if s.start == 1: return (3*np.ravel(s.rate(t0+dt/3))-v1)/2, v1
        return np.ravel(s.v), v1
    def pair(s, Ms, Ks, S2, M0, M1, dt):
        Mb = (Ms[0]+Ms[1])/2; A = M0/2; B = Mb/2; C = -Mb/2; D = M1/2
        for S, K, z in zip(S2, Ks, q2):
            A = A+dt/2*(1-z)**2*(S+K); B = B+dt/2*z*(1-z)*(S+K); C = C+dt/2*z*(1-z)*(S+(0*K if s.plant == 'lowK' else K)); D = D+dt/2*z*z*(S+(0*K if s.plant == 'lowK' else K))
        return sp.bmat([[A, B], [C, D]], 'csr')
    def step(s, dt, q1, v1, vg=None):
        F = s.F; told = F.told; n = F.n; t0 = s.t; geo = []
        for z in q2: q, v = s.pose(t0+z*dt), s.rate(t0+z*dt); g, Mt, Mo, K, Ko = s.mats(q, v, 3); geo.append((g, Mt, np.ravel(v), K, Ko))
        g1, M1, M1o, _, _ = s.mats(q1, v1, 1); x0 = s.x; M0 = s.M0; va, vb = s.line(dt)
        if s.ab is None: a, b = x0, x0
        else: a0, b0, d0 = s.ab; a, b = b0, b0+(b0-a0)*dt/d0                            # first guess of the carrying flow: the last line carried on
        hold = np.concatenate([told, told+n]); L = np.concatenate([M0@x0, np.zeros(n)]); gone = []
        for k in range(s.passes):
            S2 = []
            for (g, _, v, _, _), z in zip(geo, q2): c = a+z*(b-a); c[told] = v; N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2 if s.skew else N)
            y, r, e0, e1, nz = solve_pair(s.pair([x[1] for x in geo], [x[3] for x in geo], S2, M0, M1, dt), L, hold, np.concatenate([va, vb])); gone.append(float(np.sqrt(max((y[n:]-b)@(M1@(y[n:]-b)), 0)/max(y[n:]@(M1@y[n:]), 1e-300)))); a, b = y[:n], y[n:]
        m = len(told); ra, rb = r[:m], r[m:]; ex = lambda M, u, w=None: .5*u@(M@(u if w is None else w)); xs = [a+z*(b-a) for z in q2]
        info = dict(energy=ex(M1o, b), weak=ex(M1, b)-ex(M1o, b), loss=dt/2*sum(x@(g[4]@x) for x, g in zip(xs, geo)), work=float(ra@va+rb@vb)); full = dt/2*sum(x@(g[3]@x) for x, g in zip(xs, geo)); info['weak_loss'] = full-info['loss']
        info.update(book1=ex(M1, b)-ex(M0, x0)+ex(M0, a-x0)+full-info['work'], book2=0., lost_by_step=ex(M0, a-x0), rest_first=e0, rest=e1, filled=nz, change=gone, thrown_start=ra.tolist(), thrown_end=rb.tolist())
        if not np.isfinite([v for v in info.values() if np.ndim(v) == 0]).all(): raise Stop('energy not finite')
        if e1 > 1e-8: s.log('LOUD t %.4f: the solve leaves %.1e of its load' % (t0+dt, e1))
        f = (4*rb+(2 if s.plant == 'sign' else -2)*ra)/dt; info.update(force=f, push=(ra+rb)/dt, x=b, a=a, b=b, K1=None, M1=M1, r1=None, g1=g1, points=len(g1[1][1]), pieces=len(g1[1][3]))
        return info
    def advance(s, dt, deep=0):
        t1 = s.t+dt; w = time.time(); q1, v1 = s.pose(t1), s.rate(t1); o = s.step(dt, q1, v1); trials = 1
        if s.alarm: s.look(o, dt, t1)
        s.ab = (o['a'], o['b'], dt); s.x, s.M0 = o['x'], o['M1']; s.q, s.v, s.t, s.k = np.array(q1, float), np.array(v1, float), t1, s.k+1
        h = {k: v for k, v in o.items() if k not in ('x', 'a', 'b', 'M1', 'g1', 'r1', 'K1')}; h.update(t=t1, q=s.q, v=s.v, trials=trials, step=dt, flow=[] if s.points is None else s.F.flow(o['g1'][0], o['x'], s.points).tolist(), gap=float(gaps(s.F, s.q).min()), wall=time.time()-w); s.hist.append(h); return h
    def look(s, o, dt, t1):
        """the friction at the step's end summed again with finer pieces"""
        c, pc = o['g1']; al, wa = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x'], True); o['water_energy'], o['water_loss'] = wa[0]/2, wa[1]*dt; base = s.F.sums(c, pc, 8, o['x']); o['alarm'] = al[1]/max(base[1], 1e-300)-1; abs(o['alarm']) > 1e-3 and s.log('ALARM t %.4f: friction summed again differs by %.2e' % (t1, o['alarm']))
