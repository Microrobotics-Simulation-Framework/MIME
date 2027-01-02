"""step.py: one step = one solve of carrying and friction together (Radau, dG(1)). The flow in the step is a line, x(s) = a + s (b - a), s from 0 to 1, with a jump from the last flow to a; b is the flow at the end.
Told and free motions, rigid and storing matter go the same way: L_q = the rows that read a body's speeds (x, y, turn) off the flow at the inner time s_q; told speeds are held there by the pushes f_q they take, free ones feel the given pushes p_q."""
import time, numpy as np, scipy.sparse as sp
import form as fo, solve as so, places as pl, matter as mt
from form import Stop
FLOW, MOST = 1e-3, 25                                            # a step is settled when a trial changes the flow, and the told pushes, by less than this share; trials at most
Z = (.5-1/np.sqrt(12), .5+1/np.sqrt(12)); ends = lambda z: (1-z, z); ex = lambda M, u: .5*float(u@(M@u))
class Again(Stop): """this step can't be settled: take two halves"""
class March:
    def __init__(s, F, scene, say=print):
        s.F, s.c, s.say = F, scene, say; s.nb = len(scene.q0); s.told = scene.told; s.t = 0.; s.q = scene.q0.copy(); s.hist = []; s.r = F.rigid; s.m = {b+1: mt.Matter(F, b+1, d['G'], d['stretch'], scene.q0[b, 2], scene.q0[b, :2]) for b, d in enumerate(scene.bodies) if 'G' in d}
        s.free = ~s.told[s.r]; s.X = {b: m.X for b, m in s.m.items()}; s.P = {b: m.P for b, m in s.m.items()}; s.x = np.zeros(F.n); s.line = (s.x, s.x, 1.); s.rate = None; s.slope = None; o = s.look(s.q, {b: (P, 0*P) for b, P in s.P.items()}, None, 3); s.M0 = o[1]; s.R0 = s.own(o[2]); s.turn = []; s.top = 0.
        s.n = int(s.free.sum()); s.w = np.concatenate([np.ones(s.n)]+[np.full(2*m.N, m.N**-.5) for m in s.m.values()])          # the unknown end places: of free rigid motions, of storing matter; the weight of each in a product
    # ----- the unknown places as one row
    def pack(s, q, X): return np.concatenate([q[s.r][s.free]]+[X[b].ravel() for b in s.m])
    def unpack(s, z, t):
        q = s.c.pose(t).copy(); y = q[s.r]; y[s.free] = z[:s.n]; q[s.r] = y; X = {}; i = s.n
        for b, m in s.m.items(): X[b] = z[i:i+2*m.N].reshape(-1, 2); i += 2*m.N
        return q, X
    def gaps(s, z, t): q, X = s.unpack(z, t); return s.F.gaps(q[s.r], {b: (m.corners(X[b]), 0) for b, m in s.m.items()})
    # ----- matrices at one place
    def look(s, q, bent, v, want, c=None):
        F = s.F; g = F.place(q[s.r], None if v is None else v[s.r], bent); pc = F.pieces(g); M, K, N = F.sums(g, pc, want, c); Mw, Kw = F.weak(g); return (g, pc), M+F.solid+F.eps*Mw, None if K is None else K+F.eps*Kw, N
    def own(s, K):
        """the rigid bodies' own resistance: what their speeds alone feel when the rest of the flow is at its least"""
        n = len(s.F.told); f = so.Solver(K, s.F.told) if n else None; R = f(np.zeros((s.F.n, n)), np.eye(n))[1] if n else np.zeros((0, 0)); n and f.free(); return (R+R.T)/2
    def mean(s, q1, R1, P1):
        """own resistance as its mean over the way of the step; every gap runs evenly"""
        q0, q1 = s.q[s.r], q1[s.r]; u, w = pl.three(s.F.gaps(q0), s.F.gaps(q1)); q = s.q.copy(); q[s.r] = pl.even_way(s.F, q0, q1, u, s.free); Rh = s.own(s.look(q, s.bent(P1, u), None, 3)[2]); return sum(c*(T.T@R@T) for c, R, T in ((c, R, pl.turned(s.F, q0, q1, p)) for c, R, p in zip(w, (s.R0, Rh, R1), (q0, q[s.r], q1))))
    def bent(s, P1, z, dt=1., bow=None):
        """grids of storing matter at the share z of the step: on the straight way, the matter's corners on the matter's own bent one, the coat after them"""
        o = {}
        for b, m in s.m.items(): D = 0*m.P if bow is None else m.smooth(bow[b]); o[b] = (s.P[b]+z*(P1[b]-s.P[b])+4*z*(1-z)*D, ((P1[b]-s.P[b])+4*(1-2*z)*D)/dt)
        return o
    # ----- one trial of a step
    def trial(s, dt, z1, old):
        """the step to the trial end places z1, carried by the trial before (old; None: by the last step's line, carried on). Changes nothing kept"""
        F, c, r, n = s.F, s.c, s.r, s.F.n; t0, t1 = s.t, s.t+dt; q1, X1 = s.unpack(z1, t1); P1 = {b: m.coat(X1[b]) for b, m in s.m.items()}; T, C = F.told, F.con
        vb = c.rate(t1); va = 2*(c.pose(t1)-c.pose(t0))/dt-vb; m1, m2 = c.push(t0, t0+dt/2), c.push(t0+dt/2, t1); p = [(m1+m2)/2+2*(m2-m1)*(z-.5) for z in Z]; w = [va+z*(vb-va) for z in Z]      # told: the line's mean is the told way. Outer push: its two moments over the step
        a, b = old['line'] if old else (s.line[1], s.line[1]+(s.line[1]-s.line[0])*dt/s.line[2]); g = []; L = []; V = []
        for k, z in enumerate(Z):
            q = s.q+dt*(z*va+z*z/2*(vb-va)); v = w[k].copy()
            if s.n: y, d = q[r], v[r]; y[s.free] = pl.even_way(F, s.q[r], q1[r], z, s.free)[s.free]; d[s.free] = pl.even_rate(F, s.q[r], q1[r], z, s.free)[s.free]/dt; q[r], v[r] = y, d
            y = a+z*(b-a); e = v[r].ravel()-y[T]; y[T] += e; y[C] -= old['follow'][k]@e if old else 0.          # bodies carry with their grids' speeds; their constants follow with the least friction
            g.append((*s.look(q, s.bent(P1, z, dt, old and old['bow']), v, 7, y), q)); l = sp.lil_matrix((3*s.nb, n)); l[[3*i+j for i in r for j in range(3)], T] = 1; V.append({}); d = g[-1][0][0]
            l = l.tocsr()
            for i, m in s.m.items(): V[k][i] = m.speeds(d, s.X[i]+z*(X1[i]-s.X[i])+(4*z*(1-z)*old['bow'][i] if old else 0)); h, _ = m.means(d, V[k][i]); l = l+sp.vstack([sp.csr_matrix((3*(i-1), n)), h, sp.csr_matrix((3*(s.nb-i), n))])
            L.append(l.tocsr())
        G1, M1, K1, _ = s.look(q1, {i: (P, 0*P) for i, P in P1.items()}, None, 3); R1 = s.own(K1); R = [s.own(x[2]) for x in g]; A = [x[2]+(x[3]-x[3].T)/2 for x in g]
        if s.n: Rm = s.mean(q1, R1, P1); E = L[0][[3*i+j for i in r for j in range(3)]]; D = [E.T@sp.csr_matrix(Rm-x)@E for x in R]; A = [x+y for x, y in zip(A, D)]; R = [Rm, Rm]
        # the pair of rows for a and b
        Mb = (g[0][1]+g[1][1])/2; B = [[s.M0/2, Mb/2], [-Mb/2, M1/2]]; load = np.r_[s.M0@s.x, np.zeros(n)]
        for i in (0, 1):
            for j in (0, 1): B[i][j] = B[i][j]+dt/2*sum(ends(z)[i]*ends(z)[j]*x for z, x in zip(Z, A))
        out = [L[k].T@np.where(s.told, 0, p[k]).ravel() for k in (0, 1)]; H = [np.zeros(n), np.zeros(n)]
        for i, m in s.m.items():                                    # matter's places go like the flow: X(s) = X_a + s (X_b - X_a), X_b = X_0 + dt (w_1 + w_2) / 2, X_a = X_0 + dt sum (1/2 - s_q) w_q
            f = [m.load(c.carried, t0+z*dt) for z in Z]; X0 = s.X[i].ravel()
            for k, z in enumerate(Z):
                H[k] = H[k]+f[k]@V[k][i]; out[k] = out[k]+V[k][i].T@(f[k]-m.pull(X0))
                for l, y in enumerate(Z):
                    h = dt*dt/2*((1-z)*(.5-y)+z*.5)*(V[k][i].T@(m.C0@V[l][i]))
                    for u in (0, 1):
                        for v in (0, 1): B[u][v] = B[u][v]+ends(z)[u]*ends(y)[v]*h
        for u in (0, 1): load[u*n:(u+1)*n] += dt/2*sum(ends(z)[u]*o for z, o in zip(Z, out))
        hold = np.flatnonzero(s.told.ravel()); m = len(hold); f = so.Solver(sp.bmat(B, 'csr'), (), False); Q = np.zeros((2*n, 2*m)); want = np.concatenate([x.ravel()[hold] for x in w])
        for k, z in enumerate(Z): h = L[k][hold].toarray().T; Q[:, k*m:k*m+m] = np.concatenate([(1-z)*h, z*h])
        y = f(np.column_stack([load, dt/2*Q]))[0]; f.free(); fq = np.linalg.solve(Q.T@y[:, 1:], want-Q.T@y[:, 0]) if m else np.zeros(0); y = y[:, 0]+y[:, 1:]@fq; a1, b1 = y[:n], y[n:]; xs = [a1+z*(b1-a1) for z in Z]; push = np.stack([np.where(s.told, 0, x) for x in p]); push.reshape(2, -1)[:, hold] = fq.reshape(2, m)
        # what comes out
        W = [np.concatenate([(L[k]@x).reshape(-1, 3)[r][s.free]]+[V[k][i]@x for i in s.m]) for k, x in enumerate(xs)]; z0 = s.pack(s.q, s.X); new = z0+dt/2*(W[0]+W[1]); Xa = {i: s.X[i].ravel()+dt*sum((.5-z)*(V[k][i]@xs[k]) for k, z in enumerate(Z)) for i in s.m}; Xn = s.unpack(new, t1)[1]
        loss = dt/2*sum(2*ex(g[k][2], x)+(float(x@(D[k]@x)) if s.n else 0.) for k, x in enumerate(xs)); work = dt/2*sum(float(push[k].ravel()@(L[k]@x)+H[k]@x) for k, x in enumerate(xs)); stored = sum(m.energy(Xn[i]) for i, m in s.m.items()); lost = ex(s.M0, a1-s.x)+sum(m.energy(Xa[i]-s.X[i].ravel()) for i, m in s.m.items()); E0 = ex(s.M0, s.x)+sum(m.energy(s.X[i]) for i, m in s.m.items()); E = ex(M1, b1)+stored; l = (1-Z[0])/(Z[1]-Z[0])
        force = push[0]+l*(push[1]-push[0]); k = s.told[r]; film = (R1@vb[r].ravel()-l*R[1]@w[1][r].ravel()-(1-l)*R[0]@w[0][r].ravel()).reshape(-1, 3); y = force[r]; y[k] += film[k]; force[r] = y          # the closing film's part is read at the end place, not on the line through the two inner values
        return dict(new=new, line=(a1, b1), rate=W, follow=[np.linalg.solve(x[2][C][:, C].toarray(), x[2][C][:, T].toarray()) for x in g] if len(C) else [np.zeros((0, 0))]*2, bow={i: -dt/8*np.sqrt(3)*(V[1][i]@xs[1]-V[0][i]@xs[0]).reshape(-1, 2) for i in s.m},
            change=float(np.sqrt(max(2*ex(M1, b1-b), 0)/max(2*ex(M1, b1), 1e-300))), q=q1, v=(np.where(s.told, vb, (L[1]@b1).reshape(-1, 3))), P=P1, X=Xn, M=M1, R=R1, G=G1, K=K1, force=force, push=push.mean(0), energy=E, stored=stored, loss=loss, work=work, rise=E+loss-work-E0, book=E+loss+lost-work-E0, turn=max(abs(work), loss, 1e-300), fold=min([m.det(Xn[i]) for i, m in s.m.items()]+[1.]))
    # ----- settling
    def settle(s, dt, slope):
        """trials until nothing moves: each is carried by the flow of the one before, so the settled step carries itself. Where places are unknown (free bodies, storing matter) each trial stands at the end places z the last ones lead to: z = start + step x mean speed of the flow (Broyden on the inverse slope, kept as rows)"""
        t1 = s.t+dt; z0 = s.pack(s.q, s.X); g = s.gaps(z0, s.t); H = list(slope or []); w = s.w; big = lambda a: float(abs(a).max()) if len(a) else 0.
        def times(v, turn=False): y = v.copy(); [y.__iadd__((d*(e@v)) if not turn else (e*(d@v))) for d, e in H]; return y
        def cut(z, d):
            k = 1.
            while len(z) and (s.gaps(z+k*d, t1) < .1*g).any():
                k /= 2
                if k < 1e-9: raise Again('no move without crossing, gap %.2e' % g.min())
            return k*d
        u = 0*z0 if s.rate is None else s.rate[0][0]+(1+dt/(2*s.rate[1])-Z[0])/(Z[1]-Z[0])*(s.rate[0][1]-s.rate[0][0]); z = z0+cut(z0, dt*u); miss = o = None; best = (9.,); g = s.gaps(z, t1); seen = []
        if (g <= 0).any(): raise (Again if len(z) else Stop)('skins cross: gap %.2e' % g.min())
        for n in range(1, MOST+1):
            old, o = o, s.trial(dt, z, o); m = w*(z-o['new']); o['trials'] = n; o['last'] = 1. if n == 1 else big((o['push']-old['push'])[s.told])/max(s.top, big(o['push'][s.told]), 1e-300); move = max(o['change'], o['last']); seen.append(move); r = min(move/seen[-2], .99) if n > 2 else .5; o['open'] = move*r/(1-r)     # what the trials not made would still move, if each change is the same share of the one before
            if miss is not None and len(z): d = w*(z-last); y = times(m-miss); H.append(((d-y)/(d@y), times(d, True)))
            dz = -times(m)/w; g = s.gaps(z, t1); dg = big((s.gaps(z+dz, t1)-g)/g) if big(dz) < 1 else 9.; way = max(big(z-z0), 1e-12); far = max(way, dt*np.sqrt(2*o['energy']/max(s.F.rho*s.F.area, 1e-300))); off = big(z-o['new'])/far; o['passes'] = seen
            if n > 1 and big(dz) <= 1e-7*way and dg <= 1e-6 and off < 1e-3 and move < FLOW: o['slope'] = (dt, H); return o
            e = max(big(dz)/far, .1*dg, off, move)                       # the next move alone can be small because the slope is steep: the miss counts too
            if n > 1 and e < .5*best[0]: best = (e, n, o, g.min())
            if len(z) and best[0] < 1e-3 and (n-best[1] >= 4 or n == MOST): s.say('NOISE t %.5f: settled to %.1e of the way only, gap %.2e' % (t1, best[0], best[3])); best[2]['slope'] = None; return best[2]
            last, miss = z, m; z = z+cut(z, dz)
        raise (Again if len(z) else Stop)('next move %.1e, miss %.1e of the way, flow %.1e, gap %.2e, after %d trials' % (big(dz)/way, off, move, g.min(), MOST))
    def advance(s, dt, deep=0):
        w0 = time.time(); so.Solver.worst = 0.; old = s.slope[1] if s.slope and s.slope[0] == dt else None
        try:
            try: o = s.settle(dt, old)
            except Again:
                if not old: raise
                o = s.settle(dt, None)                              # the last step's slope misled: once more from slope 1
        except Again as e:
            if deep == 4: raise Stop('after four halvings: '+str(e))
            s.say('HALVED at t %.5f, step %g: %s' % (s.t, dt, e)); s.advance(dt/2, deep+1); return s.advance(dt/2, deep+1)
        t1 = s.t+dt; num = [o[k] for k in ('energy', 'loss', 'work', 'rise', 'book')]; s.turn.append(o['turn']); size = np.mean(s.turn)
        if not np.isfinite(num).all(): raise Stop('energy not finite')
        if o['fold'] <= 0: raise Stop('matter folded: %.3f' % o['fold'])
        s.top = max(s.top, float(abs(o['push']).max())); o['grown'] = float((s.gaps(s.pack(o['q'], o['X']), t1)/s.gaps(s.pack(s.q, s.X), s.t)).max())
        f = [s.F.sums(o['G'][0], p, 8, o['line'][1]).sum(0)[1] for p in (o['G'][1], s.F.pieces(o['G'][0], .5, 14))]; o['again'] = (f[1]-f[0])/max(f[0], 1e-300)
        if any(s.t-1e-9 < x < t1-1e-9 for x in s.c.jumps): s.say('JUMP of a told speed in the step to t %.4f: its push is meant, its end force is not (given as nan)' % t1); o['force'] = o['force']+np.where(s.told, np.nan, 0)
        for name, v, line in (('RISE: energy above the work', o['rise']/o['turn'], 1e-6), ('BOOKS open', abs(o['book'])/size, 1e-6), ('TRIALS UNFINISHED: they would still move the push, as a share,', o['open'], .005), ('LEFTOVER of a solve, true pivoting used', so.Solver.worst, so.LINE), ('BOUNCE: a gap grew', o['grown'], 1e3), ('SUMS: friction summed again differs', abs(o['again']), 1e-3)): v > line and s.say('%s by %.1e, t %.4f' % (name, v, t1))
        s.line = (*o['line'], dt); s.rate = (o['rate'], dt); s.slope = o.get('slope'); s.x, s.M0, s.R0, s.P, s.X, s.t = o['line'][1], o['M'], o['R'], o['P'], o['X'], t1; turn = s.q[:, 2]+dt*o['v'][:, 2]; s.q = o['q'].copy()
        for i, m in s.m.items(): m.P = s.P[i]; s.q[i-1, :2] = m.means(o['G'][0], m.speeds(o['G'][0], s.X[i]))[1]; s.q[i-1, 2] = s.q[i-1, 2] if s.told[i-1, 2] else turn[i-1]
        h = {k: o[k] for k in ('force', 'push', 'q', 'v', 'energy', 'stored', 'loss', 'work', 'rise', 'book', 'fold', 'change', 'last', 'open', 'passes', 'again', 'grown', 'trials')}; g = s.F.gaps(s.q[s.r], {i: (P, 0) for i, P in s.P.items()}); h.update(t=t1, step=dt, q=s.q, left=so.Solver.worst, gap=float(g.min()), wall=time.time()-w0); s.hist.append(h); return h
