"""step.py: the solver with its stops, the step (R14 to R16, R19, R21), the march and its books."""
import sys, time, numpy as np, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import form as fo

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
def told_solve(A, load, told, val, spd):
    """A x = load with x[told] = val; the rows of the told ones are left over: returns x and A x - load there. load, val may have two columns."""
    n = A.shape[0]; fr = np.ones(n, bool); fr[told] = False; fr = np.flatnonzero(fr); A = A.tocsr(); x = np.zeros_like(load); x[told] = val; b = (load-A@x)[fr]; f = factor(A[fr][:, fr], spd); x[fr] = f(b).reshape(b.shape); f.free()
    if not np.isfinite(x).all(): raise Stop('not finite')
    return x, A[told]@x-load[told]
q2 = (.5-1/np.sqrt(12), .5+1/np.sqrt(12))

class March:
    """one body of water with its bodies; pose, rate: told motion as functions of time (None for a free body); push_mean(t0, t1): outer push."""
    def __init__(s, F, q0, pose=None, rate=None, push_mean=None, free=(), passes=2, two=False, end=False, alarm=True, skew=True, log=print):
        s.F, s.end = end; s.pose, s.rate, s.push, s.free, s.passes, s.two, s.alarm, s.skew, s.log = F, pose, rate, push_mean, list(free), passes, two, alarm, skew, log; s.nb = F.nb-1; s.fr = np.array([3*b+k for b in s.free for k in range(3)], int); s.t = 0.; s.q = np.array(q0, float).reshape(-1, 3); s.v = np.zeros_like(s.q); s.x = np.zeros(F.n); s.xo = None; s.p = None; s.rl = None; s.k = 0; s.vo = s.v.copy(); s.M0 = s.mats(s.q, None, 1)[1]; s.hist = []; s.J = None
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
            g, Mt, *_ = s.mats(q, v, 1); geo.append((g, Mt, np.ravel(v)))
        g1, M1, M1o, K1, K1o = s.mats(q1, v1, 3); x0 = s.x; xo = x0 if s.xo is None else s.xo; M0 = s.M0; load = x0[:, None] if plain else np.stack([x0, s.p], 1); val = np.ravel(s.v)[tb][:, None] if plain else np.stack([np.ravel(s.v)[tb], np.ravel(s.vo)[tb]], 1)
        a, b = x0, 2*x0-xo                                                 # first guess of the flow in the step (R14): x0 + s (x0 - x-1)
        for k in range(s.passes):
            S2 = []
            for (g, _, v), z in zip(geo, q2): c = a+z*(b-a); c = c.copy(); c[told] = v; N = F.sums(*g, 4, c)[2]; S2.append((N-N.T)/2 if s.skew else N)
            aa, bb, r = s.carry([x[1] for x in geo], S2, M0, M1, dt, load, told[tb], val); a, b = aa[:, 0], bb[:, 0]
            if s.end and k < s.passes-1: b = told_solve((M1+dt*K1).tocsr(), (M1@b)[:, None], told, np.ravel(v1)[:, None], True)[0][:, 0]        # TEST ONLY (end=1): c on the straight way from a to the first pass's flow AFTER friction
        b = bb[:, 0]; th = dt if plain else 2*dt/3; d = b if plain else (4*b-bb[:, 1])/3; L = (M1@d)[:, None]; x, r2 = told_solve((M1+th*K1).tocsr(), L, told, np.ravel(v1)[:, None], True); x = x[:, 0]; R1 = np.zeros(3*s.nb); R1[tb] = r[:, 0]
        if plain: f = (R1+r2[:, 0])/dt
        else: Rb = np.zeros(3*s.nb); Rb[tb] = r[:, 1]; f = r2[:, 0]/th+(2*R1-(Rb+s.rl)/2)/dt
        Kx = K1@x; ex = lambda M, y: .5*y@(M@y); info = dict(energy=ex(M1o, x), weak=ex(M1, x)-ex(M1o, x), loss=dt*(x@(K1o@x)), weak_loss=dt*(x@Kx-x@(K1o@x)), work=float(R1@np.ravel(s.v)+r2[:, 0]@np.ravel(v1)) if plain else dt*float(f@np.ravel(v1)))
        e0 = ex(M0, x0); eb = ex(M1, b); info['book1'] = eb-e0+ex(M0, a-x0)-R1@np.ravel(s.v); info['book2'] = (ex(M1, x)-eb+ex(M1, x-b)+dt*x@Kx-r2[:, 0]@np.ravel(v1)) if plain else 0.; info['lost_by_step'] = ex(M0, a-x0)+(ex(M1, x-b) if plain else 0.)
        if not plain: info['own'] = (x@(M1@x)+(2*x-b)@(M1@(2*x-b)))/4; info['own_before'] = (b@(M1@b)+(2*b-bb[:, 1])@(M1@(2*b-bb[:, 1])))/4
        if not plain: i2 = r2[:, 0]@np.ravel(v1)*dt/th; info['book_own'] = info['own']-info['own_before']+dt*x@Kx-i2+ex(M1, x-2*b+bb[:, 1])/2; info['own_rise'] = info['own']-info['own_before']+dt*x@Kx-i2
        if not np.isfinite(list(info.values())).all(): raise Stop('energy not finite')
        info.update(force=f, x=x, b=b, M1=M1, r1=R1, g1=g1, points=len(g1[1][1]), pieces=len(g1[1][3])); return info
    def advance(s, dt):
        t1 = s.t+dt; w = time.time()
        if len(s.free): q1, v1, o, trials = s.balance(dt, t1)
        else: q1, v1 = s.pose(t1), s.rate(t1); o = s.step(dt, q1, v1); trials = 1
        if s.alarm: c, pc = o['g1']; al = s.F.sums(c, s.F.pieces(c, s.F.theta/2, 14), 8, o['x']); o['alarm'] = al[1]*dt/max(o['loss'], 1e-300)-1; o['loss14'] = al[1]*dt; o['weight_areas'] = al[3:].tolist(); abs(o['alarm']) > 1e-3 and s.log('ALARM t %.4f: friction summed again differs by %.2e' % (t1, o['alarm']))
        s.xo, s.vo = s.x, s.v; s.x, s.p, s.rl, s.M0 = o['x'], o['b'], o['r1'], o['M1']; s.q, s.v, s.t, s.k = np.array(q1, float), np.array(v1, float), t1, s.k+1; h = {k: v for k, v in o.items() if k not in ('x', 'b', 'M1', 'g1', 'r1')}; h.update(t=t1, q=s.q, v=s.v, trials=trials, wall=time.time()-w); s.hist.append(h); return h
    def balance(s, dt, t1, tol=1e-8, most=12):
        """R16: Newton for the places at the step's end: tell the speed (P1 - P0) / dt, both stages, the leftover must be the push. The slope by differences of 1e-6, then kept and updated (Broyden)."""
        P = np.ravel(s.push(s.t, t1))[s.fr]; fr = s.fr; q0 = np.ravel(s.q); m = np.ravel(s.F.mass)[fr]
        def run(u): v = np.zeros(3*s.nb) if s.rate is None else np.ravel(s.rate(t1)).copy(); q = q0.copy() if s.pose is None else np.ravel(s.pose(t1)).copy(); v[fr] = u; q[fr] = q0[fr]+dt*u; o = s.step(dt, q.reshape(-1, 3), v.reshape(-1, 3)); return o['force'][fr]-P, o, q, v
        u = np.ravel(s.v)[fr].copy(); n = 0; scale = max(abs(np.ravel(s.push(0, s.t+dt))).max(), abs(s.pmax) if hasattr(s, 'pmax') else 0, 1e-300)
        while True:
            try: g, o, q, v = run(u); break
            except Crossed: u = u/2
        s.pmax = scale = max(scale, abs(m*u/dt).max()); fresh = False
        for n in range(1, most+1):
            if abs(g).max() < tol*scale: return q.reshape(-1, 3), v.reshape(-1, 3), o, n
            if s.J is None:
                s.J = np.empty((len(fr), len(fr))); h = 1e-6/dt; fresh = True
                for i in range(len(fr)): e = u.copy(); e[i] += h; s.J[:, i] = (run(e)[0]-g)/h
            du = -np.linalg.solve(s.J, g); k = 1.
            while True:
                try: g2, o, q, v = run(u+k*du)
                except Crossed: k /= 2; (k < 1e-6) and (_ for _ in ()).throw(Stop('no place without crossing')); continue
                if abs(g2).max() > 2*abs(g).max() and not fresh: s.J = None; break          # a stale slope: make it anew here
                if abs(g2).max() > 2*abs(g).max() and k > 1/64: k /= 2; continue
                break
            if s.J is None: g, o, q, v = run(u); continue
            y, d = g2-g, k*du; s.J = s.J+np.outer(y-s.J@d, d)/(d@d); fresh = False; u, g = u+d, g2
        s.J = None; raise NotSettled('leftover %.2e of the push after %d trials' % (abs(g).max()/scale, most))
class Crossed(Stop): pass
class NotSettled(Stop): pass
def crossed(F, q):
    """a skin corner inside another outline or outside the room, or two round skins through each other"""
    q = np.reshape(q, (-1, 3)); W, H = F.K[0][2]; P = []
    for b in range(1, F.nb): c, z = np.cos(q[b-1, 2]), np.sin(q[b-1, 2]); P.append(F.K[b]@np.array([[c, z], [-z, c]])+q[b-1, :2])
    def dist(x, b):                                                       # signed distance to outline b, negative inside
        R = F.circ[b]
        if R: return np.hypot(*(x-q[b-1, :2]).T)-R
        A = P[b-1]; B = np.roll(A, -1, 0); e = B-A; r = x[:, None]-A; t = np.clip((r*e).sum(2)/(e*e).sum(1), 0, 1); d = np.hypot(*np.moveaxis(r-t[..., None]*e, 2, 0)).min(1); inn = (e[:, 0]*r[..., 1]-e[:, 1]*r[..., 0] > 0).all(1); return np.where(inn, -d, d)
    g = 9e9
    for b in range(1, F.nb):
        x = P[b-1] if len(P[b-1]) else q[b-1:b, :2]; g = min(g, (np.minimum(x, [W, H]-x).min())-F.circ[b])
        for c in range(1, F.nb):
            if c != b: g = min(g, dist(x, c).min()-F.circ[b])
    if g <= 0: raise Crossed('skins cross: gap %.2e' % g)
    return g
