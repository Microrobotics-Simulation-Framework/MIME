"""step.py: one step = one solve of carrying and friction together (Radau, dG(1)). The flow in the step is a line, x(s) = a + s (b - a), s from 0 to 1, with a jump from the last flow to a; b is the flow at the end.
Told and free motions, rigid and storing matter go the same way: L_q = the rows that read a body's speeds (x, y, turn) off the flow at the inner time s_q; told speeds are held there by the pushes f_q they take, free ones feel the given pushes p_q."""
import time, numpy as np, scipy.sparse as sp
import form as fo, solve as so, places as pl, matter as mt
from form import Stop
FLOW, STILL, MOST, TIMES, DEEP, BAD = 1e-3, 1e-5, 25, 4., 16, 4                                            # a step is settled when a trial changes the flow, and the told pushes, by less than FLOW, and the places by less than STILL of the way (ten times that of a gap); trials at most. A step in which a free body's gap changes by more than TIMES is done in halves, DEEP deep at most; one that can't be settled too, BAD deep at most
Z = (.5-1/np.sqrt(12), .5+1/np.sqrt(12)); ends = lambda z: (1-z, z);
Y, W = Z, (.5, .5); MEAN, END = True, np.inf                                   # R11CMB: places and weights in time of every sum over the step; Z stays what names a line of pushes. MEAN: free bodies feel the mean of their own resistance over the way (rules 25, 26)
def places(n, plant=False):
    global Y, W
    if n == 2: Y, W = Z, (.5, .5)
    else: y, w = np.polynomial.legendre.leggauss(n); Y, W = tuple((1+y)/2), tuple(w/2)
    if plant: m = n//2; W = tuple(np.r_[W[:m][::-1], W[m:][::-1]])      # the planted fault: outer and inner weights exchanged: still positive, still of sum one, so every book stays shut
at = lambda p, z: p[0]+(z-Z[0])/(Z[1]-Z[0])*(p[1]-p[0])           # a line told by its values at Z, read at z
line = lambda r: (sum(w*x for w, x in zip(W, r)), 12*sum(w*(y-.5)*x for w, y, x in zip(W, Y, r)))      # the nearest line to values at Y: its mean, its slope
ex = lambda M, u: .5*float(u@(M@u))
class Again(Stop): """this step can't be settled: take two halves"""
class Cut(Again): """a gap changes too much in this step: take two halves"""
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
    def mean(s, q1, R1, X1):
        """own resistance as its mean over the way of the step; every gap runs evenly"""
        q0, q1 = s.q[s.r], q1[s.r]
        u, w = pl.three(s.F.gaps(q0), s.F.gaps(q1))
        q = s.q.copy(); q[s.r] = pl.even_way(s.F, q0, q1, u, s.free)
        Rh = s.own(s.look(q, s.bent(X1, u), None, 3)[2])
        o = 0
        for c, R, at in zip(w, (s.R0, Rh, R1), (q0, q[s.r], q1)):
            T = pl.turned(s.F, q0, q1, at); o = o+c*(T.T@R@T)
        return o
    def bent(s, X1, z, dt=1., bow=None):
        """grids of storing matter at the share z: the matter's corners where the matter is (the straight way and the bow of the trial before), the coat by least distortion there, as at the end; and their speeds"""
        o = {}
        for i, m in s.m.items(): D = bow[i] if bow else 0.; P = m.coat(s.X[i]+z*(X1[i]-s.X[i])+4*z*(1-z)*D); o[i] = (P, m.rate(P, (X1[i]-s.X[i]+4*(1-2*z)*D)/dt))
        return o
    # ----- one trial of a step
    def trial(s, dt, z1, old):
        """the step to the trial end places z1, carried by the trial before (old; None: by the last step's line, carried on). Changes nothing kept"""
        q1, X1 = s.unpack(z1, s.t+dt); P1 = {b: m.coat(X1[b]) for b, m in s.m.items()}
        vb = s.c.rate(s.t+dt); va = 2*(s.c.pose(s.t+dt)-s.c.pose(s.t))/dt-vb                       # told speeds: the end's is told, the line's mean is the told way
        m1, m2 = s.c.push(s.t, s.t+dt/2), s.c.push(s.t+dt/2, s.t+dt)
        o = dict(q=q1, P=P1, vb=vb, told=[va+z*(vb-va) for z in Y], outer=[(m1+m2)/2+2*(m2-m1)*(z-.5) for z in Z])      # outer push: its two moments over the step
        inner = [s.inside(dt, z, q1, X1, va, vb, old, k) for k, z in enumerate(Y)]
        o['G'], M1, K1, _ = s.look(q1, {b: (P, 0*P) for b, P in P1.items()}, None, 3); o['M'] = M1; o['R'] = s.own(K1)
        for g in inner: g['R'] = s.own(g['K']); g['extra'] = None
        if s.n and MEAN:                                         # free bodies feel the mean over the way of their own resistance
            Rm = s.mean(q1, o['R'], X1); E = inner[0]['L'][[3*i+j for i in s.r for j in range(3)]]
            for g in inner: g['extra'] = E.T@sp.csr_matrix(Rm-g['R'])@E; g['R'] = Rm
        B, load = s.pair(dt, inner, M1, o['outer'])
        a, b, push = s.held(dt, B, load, inner, o)
        return s.read(dt, o, inner, a, b, push, old)
    def inside(s, dt, z, q1, X1, va, vb, old, k):
        """everything at the inner time z: places, matrices, and the rows that read speeds off the flow: L of every body (x, y, turn), V of matter's places"""
        F, r, n = s.F, s.r, s.F.n; q = s.q+dt*(z*va+z*z/2*(vb-va)); v = va+z*(vb-va)
        if s.n:
            y, d = q[r], v[r]
            y[s.free] = pl.even_way(F, s.q[r], q1[r], z, s.free)[s.free]; d[s.free] = pl.even_rate(F, s.q[r], q1[r], z, s.free)[s.free]/dt; q[r], v[r] = y, d
        a, b = old['line'] if old else (s.line[1], s.line[1]+(s.line[1]-s.line[0])*dt/s.line[2])
        c = a+z*(b-a); e = v[r].ravel()-c[F.told]; c[F.told] += e; c[F.con] -= old['follow'][k]@e if old else 0.          # bodies carry with their grids' speeds; their constants follow with the least friction
        at, M, K, N = s.look(q, s.bent(X1, z, dt, old and old['bow']), v, 7, c)
        L = sp.lil_matrix((3*s.nb, n)); L[[3*i+j for i in r for j in range(3)], F.told] = 1; L = L.tocsr(); V = {}
        for i, m in s.m.items():
            V[i] = m.speeds(at[0])
            L = L+sp.vstack([sp.csr_matrix((3*(i-1), n)), m.means(at[0], V[i])[0], sp.csr_matrix((3*(s.nb-i), n))])
        return dict(z=z, w=W[k], M=M, K=K, S=(N-N.T)/2, L=L.tocsr(), V=V)
    def pair(s, dt, inner, M1, outer):
        """the two rows for a and b, tested by the same lines: [jump and change of speed] + [friction and carrying] + [matter's law]; and their load"""
        n = s.F.n; Mb = sum(g['w']*g['M'] for g in inner); B = [[s.M0/2, Mb/2], [-Mb/2, M1/2]]; load = np.r_[s.M0@s.x, np.zeros(n)]; out = []
        def add(z, y, A):                                        # A between the flow at z (test) and at y
            for u in (0, 1):
                for v in (0, 1): B[u][v] = B[u][v]+ends(z)[u]*ends(y)[v]*A
        for g in inner:
            p = at(outer, g['z'])
            A = g['K']+g['S']; add(g['z'], g['z'], dt*g['w']*(A if g['extra'] is None else A+g['extra'])); out.append(g['L'].T@np.where(s.told, 0, p).ravel()); g['H'] = np.zeros(n)
        for i, m in s.m.items():                                 # matter's places go like the flow: X(s) = X_a + s (X_b - X_a), X_b = X_0 + dt sum W_q w_q, X_a = X_0 + dt sum W_q (1 - 2 s_q) w_q, w = V x
            for k, g in enumerate(inner):
                z, V = g['z'], g['V'][i]; f = m.load(s.c.carried, s.t+z*dt); g['H'] = g['H']+f@V; out[k] = out[k]+V.T@(f-m.pull(s.X[i]))
                for h in inner: y = h['z']; add(z, y, dt*dt*g['w']*h['w']*((1-z)*(1-2*y)+z)*(V.T@(m.C0@h['V'][i])))
        for u in (0, 1): load[u*n:(u+1)*n] += dt*sum(g['w']*ends(g['z'])[u]*x for g, x in zip(inner, out))
        return B, load
    def held(s, dt, B, load, inner, o):
        """a, b and the pushes; the told motions' pushes go like a line (told by its values at Z), and hold the told speeds against every such line"""
        n = s.F.n; hold = np.flatnonzero(s.told.ravel()); m = len(hold); Q = np.zeros((2*n, 2*m)); want = np.zeros(2*m); phi = lambda z: (at((1., 0.), z), at((0., 1.), z))
        for g, v in zip(inner, o['told']):
            h = g['L'][hold].toarray().T; h = np.concatenate([(1-g['z'])*h, g['z']*h])
            for k, f in enumerate(phi(g['z'])): Q[:, k*m:k*m+m] += g['w']*f*h; want[k*m:k*m+m] += g['w']*f*v.ravel()[hold]
        f = so.Solver(sp.bmat(B, 'csr'), (), False); y = f(np.column_stack([load, dt*Q]))[0]; f.free()
        fq = np.linalg.solve(Q.T@y[:, 1:], want-Q.T@y[:, 0]) if m else np.zeros(0); y = y[:, 0]+y[:, 1:]@fq
        push = np.stack([np.where(s.told, 0, x) for x in o['outer']]); push.reshape(2, -1)[:, hold] = fq.reshape(2, m)
        return y[:n], y[n:], push
    def read(s, dt, o, inner, a, b, push, old):
        """what comes out: end places the speeds lead to, forces, energy and its books"""
        C, T, M1 = s.F.con, s.F.told, o['M']; x = [a+g['z']*(b-a) for g in inner]; v = [(g['L']@y).reshape(-1, 3) for g, y in zip(inner, x)]; w = [{i: g['V'][i]@y for i in s.m} for g, y in zip(inner, x)]
        o['rate'] = [np.concatenate([v[k][s.r][s.free]]+list(w[k].values())) for k in range(len(inner))]; o['rate'] = line(o['rate']); o['new'] = s.pack(s.q, s.X)+dt*o['rate'][0]; o['X'] = X = s.unpack(o['new'], s.t+dt)[1]
        jump = {i: dt*sum(g['w']*(1-2*g['z'])*w[k][i] for k, g in enumerate(inner)) for i in s.m}           # matter's places jump at the start as the flow does
        store = lambda X: sum(m.energy(X[i]) for i, m in s.m.items()); E0 = ex(s.M0, s.x)+store(s.X); stored = store(X); E = ex(M1, b)+stored; lost = ex(s.M0, a-s.x)+store(jump)
        loss = dt*sum(g['w']*(2*ex(g['K'], y)+(0. if g['extra'] is None else float(y@(g['extra']@y)))) for g, y in zip(inner, x)); work = dt*sum(g['w']*float(at(push, g['z']).ravel()@(g['L']@y)+g['H']@y) for g, y in zip(inner, x))
        l = (1-Z[0])/(Z[1]-Z[0]); force = push[0]+l*(push[1]-push[0]); r, k = s.r, s.told[s.r]             # the line through the two inner pushes, read at the end;
        film = (o['R']@o['vb'][r].ravel()-sum(g['w']*(6*g['z']-2)*g['R']@v_[r].ravel() for g, v_ in zip(inner, o['told']))).reshape(-1, 3); y = force[r]; y[k] += film[k]; force[r] = y      # the closing film's part is read at the end place instead
        w_ = np.zeros_like(force); w_[r] = film*k; o.update(film=w_, line=(a, b), v=np.where(s.told, o['vb'], (inner[-1]['L']@b).reshape(-1, 3)), force=force, push=push.mean(0), energy=E, stored=stored, loss=loss, work=work, rise=E+loss-work-E0, book=E+loss+lost-work-E0, turn=max(abs(work), loss, 1e-300), fold=min([m.det(X[i]) for i, m in s.m.items()]+[1.]))
        o['follow'] = [np.linalg.solve(g['K'][C][:, C].toarray(), g['K'][C][:, T].toarray()) if len(C) else np.zeros((0, 0)) for g in inner]; o['bow'] = {i: -dt/8*line([z[i] for z in w])[1].reshape(-1, 2) for i in s.m}
        last = old['line'][1] if old else s.line[1]+(s.line[1]-s.line[0])*dt/s.line[2]; o['change'] = float(np.sqrt(max(2*ex(M1, b-last), 0)/max(2*ex(M1, b), 1e-300)))
        return o
    # ----- settling
    def film(s, z, t):
        """the logs of the gaps in which a free or storing body takes part"""
        q, X = s.unpack(z, t); own = np.full(s.F.nb, True); own[s.r+1] = s.free.any(1); return np.log([g for i, j, g, *_ in s.F.gaps(q[s.r], {b: (m.corners(X[b]), 0) for b, m in s.m.items()}, True) if own[i+1] or (j >= 0 and own[j+1])])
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
        u = 0*z0 if s.rate is None else s.rate[0][0]+(.5+dt/(2*s.rate[1]))*s.rate[0][1]
        r = 1+(s.film(z0+1e-4*dt*u, s.t+1e-4*dt)-s.film(z0, s.t))/1e-4 if len(z0) else np.ones(1)      # the gaps' ends as shares of their starts, at the speed they have
        if TIMES < np.inf and r.min() < 1/TIMES or r.max() > TIMES: raise Cut('a gap would change by more than %g times' % TIMES)
        z = z0+cut(z0, dt*u); miss = o = None; best = (9.,); g = s.gaps(z, t1); seen = []
        if not (g > 0).all(): raise (Again if len(z) else Stop)('skins cross: gap %.2e' % g.min())
        for n in range(1, MOST+1):
            try: old, o = o, s.trial(dt, z, o)
            except Stop as e: raise (Again if len(z) else Stop)(str(e))        # a coat or a cut that fails at these places
            m = w*(z-o['new']); o['trials'] = n; o['last'] = 1. if n == 1 else big((o['push']-old['push'])[s.told])/max(s.top, big(o['push'][s.told]), 1e-300); move = max(o['change'], o['last']); seen.append(move); r = min(move/seen[-2], .99) if n > 2 else .5; o['open'] = move*r/(1-r)     # what the trials not made would still move, if each change is the same share of the one before
            if miss is not None and len(z): d = w*(z-last); y = times(m-miss); H += [((d-y)/(d@y), times(d, True))] if d@y else []
            dz = -times(m)/w; g = s.gaps(z, t1); dg = big((s.gaps(z+dz, t1)-g)/g) if big(dz) < 1 else 9.; way = max(big(z-z0), 1e-12); far = max(way, dt*np.sqrt(2*o['energy']/max(s.F.rho*s.F.area, 1e-300))); off = big(z-o['new'])/far; o['passes'] = seen
            if n > 1 and big(dz) <= STILL*way and dg <= 10*STILL and off < 1e-3 and move < FLOW:
                o['slope'] = (dt, H)
                if big(s.film(z, t1)-s.film(z0, s.t)) > np.log(TIMES): raise Cut('a gap changed by more than %g times' % TIMES)
                return o
            e = max(big(dz)/far, .1*dg, off, move)                       # the next move alone can be small because the slope is steep: the miss counts too
            if n > 1 and e < .5*best[0]: best = (e, n, o, g.min())
            if len(z) and best[0] < 1e-3 and (n-best[1] >= 4 or n == MOST): s.say('NOISE t %.5f: settled to %.1e of the way only, gap %.2e' % (t1, best[0], best[3])); best[2]['slope'] = None; return best[2]
            last, miss = z, m; z = z+cut(z, dz)
        raise (Again if len(z) else Stop)('next move %.1e, miss %.1e of the way, flow %.1e, gap %.2e, after %d trials' % (big(dz)/way, off, move, g.min(), MOST))
    def meeting(s, dt):
        """do two skins reach each other within dt at the speeds they have? Said as what it is: a film under a round or flat skin slows them in time, under a sharp corner it need not"""
        if not len(s.r) or not s.hist: return ''
        J, who = s.F.slopes(s.q[s.r]); g = s.F.gaps(s.q[s.r]); v = -J.reshape(len(g), -1)@s.hist[-1]['v'][s.r].ravel(); k = (g/np.maximum(v, 1e-300)).argmin(); i, j = who[k]
        return 'SKINS MEET at about t %.5f: body %d and %s, gap %.1e closing at speed %.2e; at the last settled place. A sharp corner can truly touch; round or flat skins are held apart by what lies between, and then this is a step that could not be settled' % (s.t+g[k]/v[k], s.r[i]+1, 'a wall' if j < 0 else 'body %d' % (s.r[j]+1), g[k], v[k]) if v[k] > 0 and g[k] < v[k]*dt else ''
    def advance(s, dt, deep=0, bad=0):
        if time.time() > END: raise Stop('time is up')
        w0 = time.time(); so.Solver.worst = 0.; old = s.slope[1] if s.slope and s.slope[0] == dt else None
        try:
            try: o = s.settle(dt, old)
            except Again as e:
                if not old or isinstance(e, Cut): raise
                o = s.settle(dt, None)                              # the last step's slope misled: once more from slope 1
        except Again as e:
            bad += not isinstance(e, Cut); deep += 1
            if deep > DEEP or bad > BAD: raise Stop(s.meeting(dt) or 'after %d halvings: ' % (deep-1)+str(e))
            isinstance(e, Cut) or s.say('HALVED at t %.5f, step %g: %s' % (s.t, dt, e)); s.advance(dt/2, deep, bad); return s.advance(dt/2, deep, bad)
        t1 = s.t+dt; num = [o[k] for k in ('energy', 'loss', 'work', 'rise', 'book')]; s.turn.append(o['turn']); size = np.mean(s.turn)
        if not np.isfinite(num).all(): raise Stop('energy not finite')
        if o['fold'] <= 0: raise Stop('matter folded: %.3f' % o['fold'])
        s.top = max(s.top, float(abs(o['push']).max())); g0, g1, g = s.gaps(s.pack(s.q, s.X), s.t), s.gaps(s.pack(o['q'], o['X']), t1), s.gaps(o['new'], t1); o['miss'] = float((abs(g-g1)/np.minimum(g0, g1)).max())      # where the step's own flow leads, less where it stands
        f = [s.F.sums(o['G'][0], p, 8, o['line'][1]).sum(0)[1] for p in (o['G'][1], s.F.pieces(o['G'][0], .5, 14))]; o['again'] = (f[1]-f[0])/max(f[0], 1e-300)
        if any(s.t-1e-9 < x < t1-1e-9 for x in s.c.jumps): s.say('JUMP of a told speed in the step to t %.4f: its push is meant, its end force is not (given as nan)' % t1); o['force'] = o['force']+np.where(s.told, np.nan, 0)
        for name, v, line in (('RISE: energy above the work', o['rise']/o['turn'], 1e-6), ('BOOKS open', abs(o['book'])/size, 1e-6), ('TRIALS UNFINISHED: they would still move the push, as a share,', o['open'], .005), ('LEFTOVER of a solve, true pivoting used', so.Solver.worst, so.LINE), ('MISS: a gap is not where the step\'s own flow leads it,', o['miss'], .01), ('SUMS: friction summed again differs', abs(o['again']), 1e-3)): v > line and s.say('%s by %.1e, t %.4f' % (name, v, t1))
        s.line = (*o['line'], dt); s.rate = (o['rate'], dt); s.slope = o.get('slope'); s.x, s.M0, s.R0, s.P, s.X, s.t = o['line'][1], o['M'], o['R'], o['P'], o['X'], t1; turn = s.q[:, 2]+dt*o['v'][:, 2]; s.q = o['q'].copy()
        for i, m in s.m.items(): m.P = s.P[i]; s.q[i-1, :2] = m.means(o['G'][0], m.speeds(o['G'][0]))[1]; s.q[i-1, 2] = s.q[i-1, 2] if s.told[i-1, 2] else turn[i-1]
        h = {k: o[k] for k in ('film', 'force', 'push', 'q', 'v', 'energy', 'stored', 'loss', 'work', 'rise', 'book', 'fold', 'change', 'last', 'open', 'passes', 'again', 'miss', 'trials')}; g = s.F.gaps(s.q[s.r], {i: (P, 0) for i, P in s.P.items()}); h.update(t=t1, step=dt, q=s.q, left=so.Solver.worst, gap=float(g.min()), wall=time.time()-w0); s.hist.append(h); return h
