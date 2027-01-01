"""step.py: one step of time. Stage 1 carries (a skew, unsymmetric solve outside the core), stage 2 is the one symmetric positive energy solve. Books, stops, alarm."""
import numpy as np, scipy.sparse as sp
import pypardiso, table as tb, matter as mt
GT = (.5-1/np.sqrt(12), .5+1/np.sqrt(12))
def stop(m): raise SystemExit('STOP '+m)
class Unsettled(Exception): pass
class Direct:
    """a factored matrix, scaled by its diagonal. spd: Cholesky, so a pivot at or below nought stops the run."""
    def __init__(s, A, spd):
        d = A.diagonal()
        if not np.isfinite(A.data).all() or (spd and not (d > 0).all()): stop('a function has no finite positive energy')
        s.d = 1/np.sqrt(abs(d)); D = sp.diags(s.d); A = (D@A@D).tocsr(); A.sort_indices(); s.full = A.astype(np.longdouble);        # leftovers of the refinement in long numbers: at a gap of 1e-4 short ones leave 1e-9 of noise in a body's way
        s.A = sp.triu(A, format='csr') if spd else A; s.A.sort_indices(); s.s = pypardiso.PyPardisoSolver(mtype=2 if spd else 11)
        try: s.s.factorize(s.A)
        except pypardiso.PyPardisoError as e: stop('a pivot at or below nought (%s)' % e)
    def __call__(s, b):
        D = s.d if b.ndim == 1 else s.d[:, None]; g = D*b; x = s.raw(g)
        for _ in range(2): x = x+s.raw((g-s.full@x).astype(float))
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
    """F: the form. told (bodies, 3): which of each body's mean speeds x, y, turning are given. v: places (one vector, see form.py), x: amounts at the last step's end, X: matter's places. passes: how often stage 1 is solved, the second carried by the first's own flow."""
    def __init__(s, F, v, told, passes=1, skew=True, X=None):
        s.F, s.passes, s.skew, s.follow, s.rub = F, passes, skew, None, False; s.jetrule, s.diag = None, []; s.n = F.n; s.told = np.broadcast_to(np.asarray(told, bool).reshape(-1, 1), (F.nb-1, 3)) if np.ndim(told) == 1 else np.array(told, bool); s.x = np.zeros(s.n); s.old = s.x.copy(); s.I = F.inert(); s.p = s.rl = None; s.k = 0; s.mid = {}; s.z = F.zd[1:]
        s.t = s.z[:, 1:][s.told&(s.z[:, 1:] >= 0)]; s.matter = {i: mt.Matter(b) for i, b in enumerate(F.b) if b.shear is not None}; s.X = X or {}; s.C0 = {i: m.C0 for i, m in s.matter.items()}; s.end = s.places(v)
    def places(s, v):
        """everything at the places v of a step's end: masses and losses without (o) and with the weak law; for matter with a grid: speeds of its places (V), rows of its mean speeds (R)"""
        v = np.array(v, float).ravel(); F = s.F; p = F.pieces(v); M, K = F.mats(p); Mw, Kw = F.weak(v); M = (M+s.I).tocsr(); o = dict(v=v, Mo=M, Ko=K, M=(M+Mw).tocsr(), K=(K+Kw).tocsr(), Kw=Kw, V={}, R={}, p=p)
        for i in s.matter: o['R'][i] = s.means(p, i); o['V'][i] = s.matter[i].reach(p['g']['C'][F.first[i]:F.first[i+1]], p['g']['L'][F.first[i]:F.first[i+1]], F.dof[list(F.tab).index(i), F.first[i]//3:F.first[i+1]//3], s.n)
        H = [o['R'][i][:, k] for i in s.matter for k in range(3) if s.told[i-1, k]]; o['H'] = np.stack(H, 1) if H else np.zeros((s.n, 0)); return o
    def means(s, p, i):                             # rows: mean speed x, y, and turning about the middle, of matter i
        F = s.F; b = F.b[i]; x = p['g']['X'][i]; k = p['mat'][p['own']] == i; A = p['w'][k].sum(); c = (p['w'][k][:, None]*p['X'][k]).sum(0)/A; J = (p['w'][k]*((p['X'][k]-c)**2).sum(1)).sum(); Mi = F.mats(p, only=i)[0]/b.rho; y = x-c; G = tb.Grid(x, b.G.T); one = np.ones(len(y)); o = 0*one; q = F.dof[list(F.tab).index(i)]; q = q[F.first[i]//3:F.first[i+1]//3]; R = np.zeros((s.n, 3)); s.mid[i] = c, A, J
        for k, (f, g, w) in enumerate(((y[:, 1], (o, one), A), (-y[:, 0], (-one, o), A), (-(y*y).sum(1)/2, (-y[:, 0], -y[:, 1]), J))): a = np.zeros(s.n); a[q.ravel()] = G.sample(f, np.stack(g, 1))[b.G.dof.ravel()]; R[:, k] = Mi@a/w
        return R
    def carry(s, dt, mid, loads, h0, rub=None):
        """stage 1. mid(s) -> places and speeds (vectors) at part s of the step. loads: old flows, the first gives the wind; rub: what friction makes of a first answer b; h0: told mean speeds of matter at the step's start. -> for each load: b, leftovers of its a and b rows added, a, pushes of the told means"""
        F, M0, M1 = s.F, s.end['M'], s.new['M']; n = s.n; G = [mid(g) for g in GT]; P = [F.pieces(v) for v, V in G]; W = [F.weak(v)[0]+s.I for v, V in G]; d = np.r_[s.t, s.t+n]; fr = np.setdiff1d(np.arange(2*n), d); y0, y1 = loads[0], 2*loads[0]-s.old; rig = s.z[:, 0] >= 0; H = sp.block_diag([s.end['H'], s.new['H']]).tocsr()
        for k in range(s.passes):
            aa, ab, ba, bb = M0/2, 0, 0, M1/2
            for g, (v, V), p, w in zip(GT, G, P, W):
                c = y0+g*(y1-y0); c[s.z[rig, 1:].ravel()] = V[:3*(F.nb-1)].reshape(-1, 3)[rig].ravel()
                if s.follow is not None: c0 = y0+g*(y1-y0); K = F.mats(p)[1]+F.weak(v)[1]; z = s.z[rig, 0]; C = K[:, z].toarray(); e = np.zeros(n); e[z] = np.linalg.solve(C[z], C.T@(c-c0)); s.jet = tuple(float(q@(K@q)) for q in (c0, c, c-e)); c = c-e if s.follow else c
                if s.jetrule in ('J', 'K', 'Jm', 'watch'):    # R10JET's lead: the constants of c are not read from old flows; they take one backward step of friction at this inner time (J), or are those of least friction (K); Jm: J's shift with the wrong sign (plant); watch: sized, not applied
                    Mq, Kq = F.mats(p); Kq = Kq+F.weak(v)[1]; z = s.z[rig, 0]; C = Kq[:, z].toarray(); mb = (Mq+w)[z][:, z].toarray(); kb = C[z]; r_ = C.T@c
                    sh = {'K': lambda: -np.linalg.solve(kb, r_)}.get(s.jetrule, lambda: -dt*np.linalg.solve(mb+dt*kb, r_))(); wt = np.sort(np.linalg.eigvals(np.linalg.solve(mb+dt*kb, dt*kb)).real); c2 = c.copy(); c2[z] += -sh if s.jetrule == 'Jm' else sh
                    s.diag.append(dict(g=float(g), const=c[z].tolist(), shift=sh.tolist(), weight=wt.tolist(), rub=[float(q@(Kq@q)) for q in (c, c2)], kin=[float(q@((Mq+w)@q)) for q in (c, c2)])); c = c if s.jetrule == 'watch' else c2
                if s.jetrule in ('A', 'A0', 'flat', 'Aw', 'A1', 'A1h', 'pflat', 'A2'):           # A: ALL free amounts of c take one backward step of friction at this inner time (speeds held); A0: the same from the last flow alone, over the time to this inner time; flat: the last flow, no drawing on, no friction; Aw: A sized, not applied
                    Mq, Kq = F.mats(p); Kq = (Kq+F.weak(v)[1]).tocsr(); Mq = (Mq+w).tocsr(); sp_ = s.z[rig, 1:].ravel(); fre = np.setdiff1d(np.arange(n), sp_); tau = g*dt if s.jetrule in ('A0', 'A1h', 'A2') else dt; y = c.copy()
                    if s.jetrule == 'A2': y = y0.copy(); y[:F.b[0].m] = c[:F.b[0].m]; y[sp_] = c[sp_]        # A0, but the ROOM's own amounts are drawn on (its functions stay where they are); the bodies' tables and constants are the last flow's
                    if s.jetrule in ('A1', 'A1h', 'pflat'): pp = y0 if s.p is None else s.p; y = y0+g*(y0-pp); y[sp_] = c[sp_]         # drawn on by the last step's own change at ONE place: the last flow less its carried start (both are amounts of the same grids)
                    if s.jetrule in ('A0', 'flat'): y = y0.copy(); y[sp_] = c[sp_]
                    c2 = y.copy()
                    if s.jetrule not in ('flat', 'pflat'): Dq = Direct((Mq+tau*Kq)[fre][:, fre].tocsr(), True); c2[fre] = Dq(Mq[fre][:, fre]@y[fre]-tau*(Kq[fre][:, sp_]@y[sp_])); Dq.free()
                    s.diag.append(dict(g=float(g), rub=[float(q@(Kq@q)) for q in (c, y, c2)], kin=[float(q@(Mq@q)) for q in (c, y, c2)], moved=float((c2-c)@(Mq@(c2-c))))); c = c if s.jetrule == 'Aw' else c2
                M, N = F.mats(p, V, c); s.first = v, V, c, M, N; M = M+w; S = ((N-N.T)/2 if s.skew else N)*dt; aa = aa+(1-g)**2/2*S; ab = ab+M/4+g*(1-g)/2*S; ba = ba-M/4+g*(1-g)/2*S; bb = bb+g*g/2*S
            A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); R = np.stack([np.r_[M0@l, np.zeros(n)] for l in loads], 1); Y = np.zeros_like(R)
            for j, l in enumerate(loads): Y[s.t, j] = Y[s.t+n, j] = l[s.t]
            D = Direct(A[fr][:, fr].tocsr(), False); Y[fr] = D(R[fr]-A[fr][:, d]@Y[d]); push = np.zeros((H.shape[1], len(loads)))
            if H.shape[1]: Z = np.zeros((2*n, H.shape[1])); Z[fr] = D(H[fr].toarray()); push = np.linalg.solve(H.T@Z, np.r_[h0, h0][:, None]-H.T@Y); Y += Z@push
            D.free(); r = A@Y-R; y0, y1 = Y[:n, 0], rub(Y[n:, 0]) if s.rub and k < s.passes-1 else Y[n:, 0]
        return Y[n:], r[:n]+r[n:], Y[:n], push
    def core(s, A, g, V1, h1, U=None, Q=None):
        """the core: [A + U Q U'] x = g, symmetric and positive (U: a few columns, by the small inverse); told speeds V1 of the rigid, h1 of the matter's means. -> x, leftover, pushes of the told means"""
        x = np.zeros(s.n); x[s.t] = V1; fr = np.setdiff1d(np.arange(s.n), s.t); H = s.new['H']; s.sys = (A[fr][:, fr].tocsr(), g[fr]-A[fr][:, s.t]@x[s.t]-(U[fr]@(Q@(U[s.t].T@x[s.t])) if U is not None else 0), fr); D = Direct(s.sys[0], True); s.sol = D(s.sys[1]); push = np.zeros(0)
        if U is not None:
            u = U[fr]; Z = D(u); C = np.linalg.inv(np.eye(len(Q))+Q@(u.T@Z))@Q; long = lambda q: np.asarray(q, np.longdouble); A_, u_, Q_ = s.sys[0].astype(np.longdouble), long(u), long(Q); s.sol = s.sol-Z@(C@(u.T@s.sol))
            for _ in range(2): e = D((s.sys[1]-A_@s.sol-u_@(Q_@(u_.T@s.sol))).astype(float)); s.sol = s.sol+e-Z@(C@(u.T@e))
        x[fr] = s.sol
        if H.shape[1]: Z = np.zeros_like(H); Z[fr] = D(H[fr]); push = np.linalg.solve(H.T@Z, h1-H.T@x); x = x+Z@push
        D.free(); return x, A@x+(U@(Q@(U.T@x)) if U is not None else 0)-g, push
    def step(s, dt, v1, V1, mid, load=None, two=False, h=None, half=False):
        """one step to the places v1 with the told end speeds V1 (rigid) and h = (start, end) of matter's told means. load: mean outer push on the amounts at v1. two: the rule of the last two flows. half: friction half at the start place, half at the end (free bodies). -> forces (bodies,3), book"""
        two = two and s.k >= 2; e0 = s.end; s.new = n = s.places(v1); V1 = np.asarray(V1, float).reshape(-1, 3)[s.told&(s.z[:, 1:] >= 0)]; f = np.zeros(s.n) if load is None else load(n); h0, h1 = (np.zeros(0),)*2 if h is None else h; F = np.zeros((s.F.nb-1, 3)); X, en = {}, lambda M, v: v@(M@v)/2; w2 = 0.
        W0 = sum(m.energy(s.X[i]) for i, m in s.matter.items()); lost = 0.
        if s.matter:                                # stored energy: a middle part of 3/4 of the step, then a backward one of 1/4; the places are where the speeds carried them
            t1, t2 = .75*dt, .25*dt; C = sum((n['V'][i].T@s.C0[i]@n['V'][i] for i in s.matter), 0*n['M']); pull = lambda X: sum(n['V'][i].T@(s.C0[i]@X[i].T.ravel()) for i in s.matter); on = lambda X, t, y: {i: X[i]+t*(n['V'][i]@y).reshape(2, -1).T for i in s.matter}
            def rub(b): y, r, l = s.core((2/t1*n['M']+n['K']+t1/2*C).tocsr(), 2/t1*(n['M']@b)+f-pull(s.X), (s.x[s.t]+V1)/2, (h0+h1)/2); X = on(s.X, t1, y); v = 2*y-b; return y, r, l, X, v, *s.core((n['M']/t2+n['K']+t2*C).tocsr(), n['M']@v/t2+f-pull(X), V1, h1)
            B, r1, A, l1 = s.carry(dt, mid, [s.x], h0, lambda b: rub(b)[5]); b = B[:, 0]; y, r, l, X, v, x, r_, l_ = rub(b); X = on(X, t2, x); r2 = t1*r+t2*r_; l2 = t1*l+t2*l_; loss, lossw = (t1*(y@(k@y))+t2*(x@(k@x)) for k in (n['Ko'], n['Kw'])); w2 = t1*(r[s.t]@y[s.t]+l@(h0+h1)/2)+t2*(r_[s.t]@x[s.t]+l_@h1); push = f@(t1*y+t2*x); lost = en(n['M'], x-v)+sum(m.energy(X[i]-(s.X[i]+t1*(n['V'][i]@y).reshape(2, -1).T)) for i, m in s.matter.items())
        elif half:                                  # K = (K_1 + T' K_0 T) / 2, T: each body's constant keeps its distance from that of least friction
            z = s.z[s.z[:, 0] >= 0, 0]; C0, C1 = e0['K'][:, z].toarray(), n['K'][:, z].toarray(); E0, E1 = np.linalg.inv(C0[z]), np.linalg.inv(C1[z]); k = len(z); U = np.concatenate([C0, C1], 1); J = np.concatenate([E0, -E1]); P = np.eye(2*k)[:, :k]; Q = J@C0[z]@J.T-J@P.T-P@J.T
            K = (n['M']+dt/2*(n['K']+e0['K'])).tocsr(); rub = lambda b: s.core(K, n['M']@b+dt*f, V1, h1, U, dt/2*Q); B, r1, A, l1 = s.carry(dt, mid, [s.x], h0, lambda b: rub(b)[0]); b = B[:, 0]; x, r2, l2 = rub(b); lost = en(n['M'], x-b); y = x.copy(); y[z] -= J.T@(U.T@x)
        else:
            rub = lambda b: s.core((n['M']+dt*n['K']).tocsr(), n['M']@b+dt*f, V1, h1); B, r1, A, l1 = s.carry(dt, mid, [s.x, s.p] if two else [s.x], h0, lambda b: rub(b)[0]); b = B[:, 0]; x, r2, l2 = s.core((n['M']+2/3*dt*n['K']).tocsr(), n['M']@(4*b-B[:, 1])/3+2/3*dt*f, V1, h1) if two else rub(b); lost = en(n['M'], x-b)
        if not s.matter: loss, lossw, push, w2 = dt*(x@(n['Ko']@x)), dt*(x@(n['Kw']@x)), dt*(f@x), r2[s.t]@x[s.t]+l2@h1
        if half: loss, lossw = (dt*(x@(n[c]@x)+y@(e0[c]@y))/2 for c in ('Ko', 'Kw'))
        r = 1.5*r2+2*r1[:, 0]-(r1[:, 1]+s.rl)/2 if two else r1[:, 0]+r2; rig = s.z[:, 0] >= 0; F[rig] = r[s.z[rig, 1:]]/dt; F[rig] *= s.told[rig]; k = 0
        for i in s.matter:
            for c in range(3):
                if s.told[i-1, c]: m = l1.shape[0]//2; F[i-1, c] = (l1[k, 0]+l1[m+k, 0]+l2[k])/dt; k += 1
        W1 = sum(m.energy(X[i]) for i, m in s.matter.items()); w1 = r1[s.t, 0]@A[s.t, 0]+(l1[:, 0]@np.r_[h0, h0] if len(h0) else 0.); o = dict(E=en(n['Mo'], x)+W1, stored=W1, E_weak=en(n['M'], x)-en(n['Mo'], x), loss=loss, loss_weak=lossw, work=w1+w2+push)
        if two: o['work'] = dt*(F[rig].ravel()@(x[s.z[rig, 1:]]+s.x[s.z[rig, 1:]]).ravel())/2
        o['E_two'] = (en(n['M'], x)+en(n['M'], 2*x-b))/2
        if two:                                     # the two-step rule's own books: its energy, and the work its leftovers do
            c, q, a2 = B[:, 1], s.p, A[:, 1]; w = 1.5*r2[s.t]@x[s.t]+(r1[s.t, 0]@s.x[s.t]+(2*r1[:, 0]-r1[:, 1])[s.t]@(2*s.x-q)[s.t])/2; o['own'] = o['E_two']-(en(e0['M'], s.x)+en(e0['M'], 2*s.x-q))/2+loss+lossw-w; o['shut'] = abs(o['own']+(en(e0['M'], A[:, 0]-s.x)+en(e0['M'], 2*A[:, 0]-a2-2*s.x+q)+en(n['M'], x-2*b+c))/2)/max(o['E_two'], abs(w), 1e-300)
        else: o['own'] = o['E']+o['E_weak']-en(e0['M'], s.x)-W0+loss+lossw-o['work']
        E_rigid = en(s.I, x); E_matter = sum(en(s.F.mats(n['p'], only=i)[0], x) for i in s.matter); o.update(E_rigid=E_rigid, E_matter=E_matter, E_water=o['E']-W1-E_rigid-E_matter)       # who holds the moving energy; the loss is all the water's
        o['turn'] = loss+abs(o['work']); o['false'] = o['E']-en(e0['Mo'], s.x)-W0+loss-o['work']
        if not two: g = en(n['M'], x)+W1-en(e0['M'], s.x)-W0+en(e0['M'], A[:, 0]-s.x)+lost+loss+lossw-o['work']; o['shut'] = abs(g)/max(en(n['M'], x), en(e0['M'], s.x), abs(w1), abs(w2), 1e-300)
        if not np.isfinite(list(o.values())).all(): stop('an energy is not finite')
        for i, m in s.matter.items():
            o['det'] = m.det(X[i])
            if not o['det'][0] > 0: stop('matter folded: det F %.3g' % o['det'][0])
        s.next = (x, b, r1[:, 0], n, X); s.a = A[:, 0]; return F, o
    def flow(s, P): return s.F.flow(s.end['v'], s.x, P)      # at the last step's end
    def accept(s): s.old = s.x; s.x, s.p, s.rl, s.end, s.X = s.next; s.k += 1
    # ---- matter moves its own grid: plain repeats until the grid's corners are where the matter's places are
    def settle(s, dt, V1, mid_q, load=None, h=None, tol=1e-8, most=15):
        F = s.F; v0 = s.end['v']; k = 3*(F.nb-1); v = v0+dt*getattr(s, 'dv', np.zeros_like(v0)); small = min(np.hypot(*(b.G.X[b.G.E[:, 1]]-b.G.X[b.G.E[:, 0]]).T).min() for b in F.b if b.shear is not None)
        ds, L, Z = [], [], []                              # misses and answers of the repeats: the next guess is their best mix (same answer, fewer repeats)
        for it in range(most):
            v[:k] = mid_q(1.)[0]; V = (v-v0)/dt
            def mid(g): q, u = mid_q(g); a, b = v0+g*(v-v0), V.copy(); a[:k], b[:k] = q, u; return a, b
            f, o = s.step(dt, v, V1, mid, load, h=h); w = v.copy(); w[k:] = np.concatenate([s.grid(i, s.next[4][i]).ravel() for i in s.matter]); d = abs(w-v).max()
            if d < tol*small: s.dv = V; o['repeats'] = it+1; return f, o
            L.append((w-v)[k:]); Z.append(w[k:]); L, Z = L[-4:], Z[-4:]; ds.append(d)
            if len(L) > 1: D = np.diff(np.stack(L, 1), axis=1); q = np.linalg.norm(D, axis=0); w[k:] -= np.diff(np.stack(Z, 1), axis=1)@(np.linalg.lstsq(D/q, L[-1], rcond=1e-6)[0]/q)
            v = w
        raise Unsettled('the soft corners did not settle: %s against %.1e' % (' '.join('%.1e' % d for d in ds), tol*small))
    def grid(s, i, X): m = s.matter[i]; x = m.G.X.copy(); k = m.ncore; x[m.G.T[m.big][:, [1, 2, 0]].ravel()[:k]] = X[m.el[:k, 1]]; return mt.coat(m.G, x)
    # ---- alarm and counts
    def alarm(s):
        """the sums again with a finer rule on finer pieces: the loss of stage 2 by its size, and stage 1's mass and carrying at its last inner time by what they do to its flow b. -> the larger relative change"""
        F = s.F; th, F.theta = F.theta, F.theta/2; F.rule((tb.product(8), 8)); l = F.loss(F.pieces(s.end['v']), s.x); v, V, c, M, N = s.first; M2, N2 = F.mats(F.pieces(v), V, c); F.theta = th; F.rule(); b = s.p; d = M.diagonal(); d = np.where(d > 1e-12*d.max(), d, np.inf); size = lambda r: np.sqrt((r*r/d).sum()); skew = lambda N: (N@b-N.T@b)/2
        o = l/max(s.x@(s.end['Ko']@s.x), 1e-300)-1, size(M2@b-M@b)/max(size(M@b), 1e-300), size(skew(N2)-skew(N))/max(size(skew(N)), 1e-300); s.alarms = [float(q) for q in o]; return max(o, key=abs)
    def counts(s):                                  # conjugate gradients on the last core solve: plain scaling, and the blocks of each body
        A, b, fr = s.sys; d = 1/A.diagonal(); x, k = cg(A, b, lambda r: d*r); o = 0; D = []
        for y in s.F.b: c = np.flatnonzero((fr >= o)&(fr < o+y.m)); D.append((c, Direct(A[c][:, c].tocsr(), True))); o += y.m
        rest = np.flatnonzero(fr >= o)
        def prec(r):
            z = np.empty_like(r); z[rest] = d[rest]*r[rest]
            for c, B in D: z[c] = B.d*B.raw(B.d*r[c])
            return z
        y, m = cg(A, b, prec); n = lambda v: np.sqrt(v@(A@v)); [B.free() for c, B in D]; return dict(plain=k, blocks=m, differ=max(n(x-s.sol), n(y-s.sol))/n(s.sol))
