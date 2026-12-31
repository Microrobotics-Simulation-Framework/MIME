"""step.py: one step of time. Stage 1 carries (a skew, unsymmetric solve outside the core), stage 2 is the one symmetric positive energy solve. Books, stops, alarm."""
import numpy as np, scipy.sparse as sp
import pypardiso, table as tb
GT = (.5-1/np.sqrt(12), .5+1/np.sqrt(12))
def stop(m): raise SystemExit('STOP '+m)
class Direct:
    """a factored matrix, scaled by its diagonal. spd: Cholesky, so a pivot at or below nought stops the run."""
    def __init__(s, A, spd):
        d = A.diagonal()
        if not np.isfinite(A.data).all() or (spd and not (d > 0).all()): stop('a function has no finite positive energy')
        s.d = 1/np.sqrt(abs(d)); D = sp.diags(s.d); A = (D@A@D).tocsr(); A.sort_indices(); s.full = A; s.A = sp.triu(A, format='csr') if spd else A; s.A.sort_indices(); s.s = pypardiso.PyPardisoSolver(mtype=2 if spd else 11)
        try: s.s.factorize(s.A)
        except pypardiso.PyPardisoError as e: stop('a pivot at or below nought (%s)' % e)
    def __call__(s, b):
        D = s.d if b.ndim == 1 else s.d[:, None]; g = D*b; x = s.raw(g)
        for _ in range(2): x = x+s.raw(g-s.full@x)
        if not np.isfinite(x).all(): stop('a solve is not finite')
        return D*x
    def raw(s, g): s.s.set_phase(33); return np.asarray(s.s._call_pardiso(s.A, np.asfortranarray(g))).reshape(g.shape, order='F')
    def free(s): s.s.free_memory(everything=True)
def cg(A, b, prec, tol=1e-10, cap=60000):           # conjugate gradients from nought; a direction of no energy stops
    x = np.zeros_like(b); r = b.copy(); z = prec(r); p = z.copy(); rz = r@z; r0 = np.sqrt(rz)
    for k in range(1, cap):
        q = A@p; e = p@q
        if not e > 0: stop('a search direction with no energy')
        a = rz/e; x += a*p; r -= a*q; z = prec(r); n = r@z
        if np.sqrt(abs(n)) <= tol*r0: return x, k
        p = z+n/rz*p; rz = n
    return x, cap

class Sim:
    """F: the form. told: which bodies' speeds are given. x: amounts at the last step's end, q: places. passes: how often stage 1 is solved, the second carried by the first's own flow."""
    def __init__(s, F, q, told, passes=2, skew=True):
        s.F, s.told, s.passes, s.skew = F, np.array(told, bool), passes, skew; s.n = F.n; s.x = np.zeros(s.n); s.old = s.x.copy(); s.q = np.array(q, float).reshape(-1, 3); s.I = F.inert(); s.z = F.zd[1:, 1:]; s.p = s.rl = None; s.k = 0; s.end = s.places(s.q)
    def places(s, q):
        """everything at the places of a step's end: masses and losses without (o) and with the weak law"""
        M, K = s.F.mats(s.F.pieces(q)); Mw, Kw = s.F.weak(q); M = (M+s.I).tocsr(); return dict(q=q, Mo=M, Ko=K, M=(M+Mw).tocsr(), K=(K+Kw).tocsr(), Kw=Kw)
    def carry(s, dt, mid, loads):
        """stage 1. mid(s) -> places and speeds of the grids at part s of the step. loads: old flows, the first gives the wind. -> for each load: b, leftovers of its a and b rows added, a"""
        F, M0, M1 = s.F, s.end['M'], s.new['M']; n = s.n; G = [mid(g) for g in GT]; P = [F.pieces(q) for q, V in G]; W = [F.weak(q)[0]+s.I for q, V in G]; told = s.z[s.told].ravel(); d = np.r_[told, told+n]; fr = np.setdiff1d(np.arange(2*n), d); y0, y1 = loads[0], 2*loads[0]-s.old
        for k in range(s.passes):
            aa, ab, ba, bb = M0/2, 0, 0, M1/2
            for g, (q, V), p, w in zip(GT, G, P, W):
                c = y0+g*(y1-y0); c[s.z.ravel()] = np.asarray(V, float).ravel(); M, N = F.mats(p, V, c); M = M+w; S = ((N-N.T)/2 if s.skew else N)*dt; aa = aa+(1-g)**2/2*S; ab = ab+M/4+g*(1-g)/2*S; ba = ba-M/4+g*(1-g)/2*S; bb = bb+g*g/2*S
            A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); R = np.stack([np.r_[M0@l, np.zeros(n)] for l in loads], 1); Y = np.zeros_like(R)
            for j, l in enumerate(loads): Y[told, j] = Y[told+n, j] = l[told]
            D = Direct(A[fr][:, fr].tocsr(), False); Y[fr] = D(R[fr]-A[fr][:, d]@Y[d]); D.free(); r = A@Y-R; y0, y1 = Y[:n, 0], Y[n:, 0]
        return Y[n:], r[:n]+r[n:], Y[:n]
    def core(s, dt, b, V1, told, f, w=1.):
        """stage 2: [M + w dt K] x = M b + w dt f, told rows hold V1. -> x, leftover"""
        A = (s.new['M']+w*dt*s.new['K']).tocsr(); x = np.zeros(s.n); t = s.z[told].ravel(); x[t] = np.asarray(V1, float)[told].ravel(); fr = np.setdiff1d(np.arange(s.n), t); g = s.new['M']@b; g[s.z[~s.told].ravel()] += w*dt*f[~s.told].ravel(); s.sys = (A[fr][:, fr].tocsr(), g[fr]-A[fr][:, t]@x[t], fr); D = Direct(s.sys[0], True); x[fr] = s.sol = D(s.sys[1]); D.free(); return x, A@x-g
    def step(s, dt, q1, V1, mid, f=None, two=False, hold=False):
        """one step to the places q1 with the end speeds V1 (of the told bodies; with `hold` of all: the balance of places reads the leftover). f: mean outer push. two: the rule of the last two flows. -> forces (n,3), book"""
        f = np.zeros_like(s.q) if f is None else np.asarray(f, float); two = two and s.k >= 2; e0 = s.end; s.new = n = s.places(np.array(q1, float)); told = np.ones(len(s.z), bool) if hold else s.told; B, r1, A = s.carry(dt, mid, [s.x, s.p] if two else [s.x]); b = B[:, 0]
        if two: x, r2 = s.core(dt, (4*b-B[:, 1])/3, V1, told, f, 2/3); r = 1.5*r2+2*r1[:, 0]-(r1[:, 1]+s.rl)/2
        else: x, r2 = s.core(dt, b, V1, told, f); r = r1[:, 0]+r2
        en = lambda M, v: v@(M@v)/2; F = r[s.z]/dt; t = s.z[told].ravel(); o = dict(E=en(n['Mo'], x), E_weak=en(n['M'], x)-en(n['Mo'], x), loss=dt*(x@(n['Ko']@x)), loss_weak=dt*(x@(n['Kw']@x)))
        push = dt*(f[~s.told]*x[s.z[~s.told]]).sum(); w1, w2 = r1[t, 0]@A[t, 0], r2[t]@x[t]; o['work'] = w1+w2+push if not two else dt*(F[told].ravel()@(x[t]+s.x[t]))/2; o['E_two'] = (en(n['M'], x)+en(n['M'], 2*x-b))/2; o['turn'] = o['loss']+abs(o['work']); o['false'] = o['E']-en(e0['Mo'], s.x)+o['loss']-o['work']
        if not two: g = en(n['M'], x)-en(e0['M'], s.x)+en(e0['M'], A[:, 0]-s.x)+en(n['M'], x-b)+o['loss']+o['loss_weak']-w1-w2-push; o['shut'] = abs(g)/max(en(n['M'], x), en(e0['M'], s.x), abs(w1), abs(w2), 1e-300)
        if not np.isfinite(list(o.values())).all(): stop('an energy is not finite')
        s.next = (x, b, r1[:, 0], n, n['q']); return F, o
    def accept(s): s.old = s.x; s.x, s.p, s.rl, s.end, s.q = s.next; s.k += 1
    # ---- alarm and counts
    def alarm(s):
        F = s.F; th, F.theta = F.theta, F.theta/2; F.rule((tb.product(8), 8)); l = F.loss(F.pieces(s.end['q']), s.x); F.theta = th; F.rule(); return l/max(s.x@(s.end['Ko']@s.x), 1e-300)-1
    def counts(s):                                  # conjugate gradients on the last core solve: plain scaling, and the blocks of each body
        A, b, fr = s.sys; d = 1/A.diagonal(); x, k = cg(A, b, lambda r: d*r); o = 0; D = []
        for y in s.F.b: c = np.flatnonzero((fr >= o)&(fr < o+y.m)); D.append((c, Direct(A[c][:, c].tocsr(), True))); o += y.m
        rest = np.flatnonzero(fr >= o)
        def prec(r):
            z = np.empty_like(r); z[rest] = d[rest]*r[rest]
            for c, B in D: z[c] = B.d*B.raw(B.d*r[c])
            return z
        y, m = cg(A, b, prec); n = lambda v: np.sqrt(v@(A@v)); [B.free() for c, B in D]; return dict(plain=k, blocks=m, differ=max(n(x-s.sol), n(y-s.sol))/n(s.sol))
