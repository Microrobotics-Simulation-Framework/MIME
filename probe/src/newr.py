"""new.py: the three-part step for told and free rigid bodies (soft ones: newsoft.py), on the frozen program's form, sums, weak law and solvers.
A step = three parts of 7/16, 7/16 and 1/8. Each part: carry the flow from the last solve place to this one (skew, outside the core), then ONE symmetric friction solve.
The first two parts read friction half way (flow 2 y - x after it), the last one at its end. The bodies' own resistance is its mean over the way of the part.
Flow that carries: the last solved flow y, moved on by the last carry's own rate of change (ahead=1), the bodies' speeds put in, one backward friction step.
Test switches (plants): mean=0 no mean over the way; ahead=0 as in round 10; told='mean' (recipe 0) or 'mid' (round 10) for 'kick'; wind=flat no friction in c; wind=line old flows drawn on; skew=0 carrying not made skew."""
import numpy as np, time, scipy.sparse as sp, step as st, form as fo, way as wy
CNT = {}; AGAIN = 1; MOVE = []
def tally(k, t): a = CNT.setdefault(k, [0, 0.]); a[0] += 1; a[1] += time.time()-t
def timed(f, name):
    def g(*a, **k): t = time.time(); r = f(*a, **k); tally(name(*a, **k), t); return r
    return g
st.factor = timed(st.factor, lambda A, spd: 'core solve' if spd else 'double solve')
fo.Form.sums = timed(fo.Form.sums, lambda s, c, pc, want, *a, **k: 'sum %s' % {1: 'mass', 2: 'loss', 3: 'mass+loss', 4: 'carrying'}.get(want, want))
fo.Form.pieces = timed(fo.Form.pieces, lambda *a, **k: 'cuts')
ex = lambda M, y: .5*float(y@(M@y))
PARTS = ((7/16, .5), (7/16, .5), (1/8, 1.))                                  # share of the step; where in the part friction is read

class March:
    def __init__(s, F, q0, pose=None, rate=None, push_mean=None, free=(), alarm=False, mean=1, ahead=2, told='kick', wind='rub', skew=1, parts=PARTS, tol=1e-3, gtol=1e-2, log=print):
        push = push_mean; s.skew = skew; s.F, s.pose, s.rate, s.push, s.free, s.mean, s.ahead, s.toldrule, s.wind, s.parts, s.tol, s.gtol, s.log = F, pose, rate, push, list(free), mean, ahead, told, wind, parts, tol, gtol, log
        s.nb = F.nb-1; s.Y = wy.Way(F); s.fixed = [b for b in range(s.nb) if b not in s.free]; s.fr = np.array([3*b+k for b in s.free for k in range(3)], int); s.tb = np.setdiff1d(np.arange(3*s.nb), s.fr); s.hist = []; s.turns = []; q0 = np.array(q0, float).reshape(-1, 3)
        z = np.zeros(F.n); v = np.ravel(rate(0.)).astype(float) if rate else np.zeros(3*s.nb); s.S = dict(t=0., q=q0, tm=0., qm=q0, x=z, y=z, a=z, old=(z, z, 1.), v=v*0, M=s.mats(q0, None, 1)[1], R=None); s.t, s.q, s.last_weak = 0., q0, 0.
    # ----- matrices
    def mats(s, q, v, want):
        F = s.F; st.crossed(F, q); c = F.place(q, v); pc = F.pieces(c); e = pc[1].sum()-F.area+sum(F.solid)
        if abs(e) > 1e-9*F.area: raise st.Stop('area of the weights off by %.1e' % e)
        M, K, _ = F.sums(c, pc, want); Mw, Kw = F.weakm(c); s.Mw, s.Kw = F.eps*Mw, F.eps*Kw; return (c, pc), None if M is None else M+F.solids()+s.Mw, None if K is None else K+s.Kw
    def own(s, K):
        """the bodies' own resistance: K with every amount but the bodies' speeds at its least (3n x 3n)"""
        T = s.F.told; f = np.setdiff1d(np.arange(s.F.n), T); K = K.tocsr(); B = K[f][:, T].toarray(); A = K[f][:, f]; z = st.factor((A+sp.diags(1e-13*A.diagonal())).tocsr(), True); Y = z(B).reshape(B.shape); z.free(); R = K[T][:, T].toarray()-B.T@Y; return (R+R.T)/2
    # ----- places
    def told(s, t): return np.array(s.pose(t), float).reshape(-1, 3)
    def between(s, q0, q1, t0, t1, u):
        """place at part u of a way: told bodies their own; with free ones the even way (every gap runs evenly)"""
        return s.Y.at(q0, q1, u, s.fixed) if s.free else s.told(t0+u*(t1-t0))
    def speed(s, q0, q1, t0, t1, u): return (s.Y.rate(q0, q1, u, s.fixed)/(t1-t0) if s.free else np.array(s.rate(t0+u*(t1-t0)), float)).reshape(-1, 3)
    # ----- one part
    def part(s, S, h, z, qe):
        """from state S over the time h to the trial end places qe; z: where friction is read, as a share of h. Returns the new state and the books; changes nothing"""
        F = s.F; told, tb, fr = F.told, s.tb, s.fr; t0, t1 = S['t'], S['t']+h; ta, tm = S['tm'], t0+z*h; hc = tm-ta; qs, qa = S['q'], S['qm']; last = z == 1.; qm = qe if last else s.between(qs, qe, t0, t1, z)
        ve = np.ravel(s.rate(t1)).astype(float) if s.rate else np.zeros(3*s.nb); way = ((qe-qs)/h).ravel(); ve[fr] = way[fr]; vs = S['v']; x0 = S['x']; kick = np.zeros(3*s.nb); ek = 0.
        if s.toldrule == 'kick' and len(tb):                                     # the flow takes the bodies' told speeds of this moment by its least change: an impulse on the told bodies, booked
            va = np.ravel(getattr(s.rate, 'after', s.rate)(t0)).astype(float); x1, r0 = st.told_solve(S['M'].tocsr(), (S['M']@x0)[:, None], told[tb], va[tb][:, None], True); kick[tb] = r0[:, 0]; ek = float(kick@(va+vs))/2; bk0 = ex(S['M'], x1[:, 0])-ex(S['M'], x0)-ek; x0 = x1[:, 0]; vs = vs.copy(); vs[tb] = va[tb]
        else: bk0 = 0.
        v = ve if last else (vs+ve)/2 if s.toldrule == 'mean' else np.ravel(s.rate(tm)).astype(float) if s.rate else ve.copy(); new_v = ve if last or s.toldrule == 'mean' else 2*v-vs
        geo = []; zz = []; kept = []
        for g in st.q2:
            vg = s.speed(qa, qm, ta, tm, g); G, M, K = s.mats(s.between(qa, qm, ta, tm, g), vg, 3 if s.wind == 'rub' else 1); w = vg.ravel()
            if s.wind == 'line': y0, y1, hp = S['old']; c = y1+(g*hc/hp)*(y1-y0)
            else: c = S['y']+(g*hc)*S['a'] if s.ahead else S['y'].copy()
            c0 = M@c if s.toldrule == 'kick' else None; c[told] = w              # kick: the solved flow with its own speeds is the load, the new speeds are held
            if s.wind == 'rub': c = st.told_solve((M+g*hc*K).tocsr(), (M@c if c0 is None else c0)[:, None], told, w[:, None], True)[0][:, 0]
            kept.append((G, M, K, w, c)); N = F.sums(*G, 4, c)[2]; geo.append(M); zz.append((N-N.T)/2 if s.skew else N)
        g1, M1, K1 = s.mats(qm, None, 3); Mw, Kw = s.Mw, s.Kw; a, b, r = st.March.carry(s, geo, zz, S['M'], M1, hc, x0[:, None], told[tb], vs[tb][:, None]); a, b = a[:, 0], b[:, 0]
        for _ in range(AGAIN):
            hh = hc; zz = []; mv = []
            for g, (G, Mz, Kz, w, c0z) in zip(st.q2, kept):
                c = (1-g)*a+g*b; c[told] = vs; L0 = (Mz@c)[:, None]; c = st.told_solve((Mz+g*hh*Kz).tocsr(), L0, told, w[:, None], True)[0][:, 0]; d = c-c0z; mv.append(float(np.sqrt(d@(Mz@d)/(c@(Mz@c)+1e-300)))); N = F.sums(*G, 4, c)[2]; zz.append((N-N.T)/2)
            kept = [(*k[:4], None) for k in kept]; MOVE.append(mv); a, b, r = st.March.carry(s, geo, zz, S['M'], M1, hc, x0[:, None], told[tb], vs[tb][:, None]); a, b = a[:, 0], b[:, 0]; break
        rc = np.zeros(3*s.nb); rc[tb] = r[:, 0]; bk1 = ex(M1, b)-ex(S['M'], x0)+ex(S['M'], a-x0)-rc@vs
        A = np.zeros((3*s.nb,)*2); Re = S['R']; E = told; z1 = z*h
        if s.mean:
            R0 = S['R'] if S['R'] is not None else s.own(s.mats(qs, None, 2)[2]); Rm = s.own(K1); Re = Rm if last else s.own(s.mats(qe, None, 2)[2]); g0, g9 = s.Y.gaps(qs), s.Y.gaps(qe); k = abs(np.log(g0/g9)).argmax(); u, w = wy.weights3(g0[k]/g9[k]); qh = s.between(qs, qe, t0, t1, u); Rh = s.own(s.mats(qh, None, 2)[2])
            T = [s.Y.turned(qs, qe, q) if s.free else np.eye(3*s.nb) for q in (qs, qh, qe)]; A = sum(c*(t.T@R@t) for c, t, R in zip(w, T, (R0, Rh, Re))); A = (A+A.T)/2; s.Rbar = A; A = A-Rm
        K = K1+(sp.csr_matrix((A.ravel(), (np.repeat(E, len(E)), np.tile(E, len(E)))), shape=(F.n, F.n)) if s.mean and s.free else 0); L = (M1@b)[:, None]; hold = told[tb]; val = v[tb][:, None]; f = np.zeros(3*s.nb)
        if s.free: f = np.ravel(s.push(t0, t1)); L[told[fr], 0] += z1*f[fr]; U = np.zeros((F.n, len(fr))); U[told[fr], np.arange(len(fr))] = 1; L = np.hstack([L, U]); val = np.hstack([val, np.zeros((len(val), len(fr)))])
        if s.ahead == 2: L = np.hstack([L, (M1@(b-x0))[:, None]]); val = np.hstack([val, np.zeros((len(val), 1))])      # what friction leaves of the carry's change: one more right side
        y, r2 = st.told_solve((M1+z1*K).tocsr(), L, hold, val, True); s.resp = y[told[fr], 1:1+len(fr)] if s.free else None; left = y[:, -1]; y = y[:, 0]; rf = np.zeros(3*s.nb); rf[tb] = r2[:, 0]; g = 1/z
        new = y if last else 2*y-b
        if not s.free and not last and s.toldrule == 'mean': new = new.copy(); new[told] = new_v                       # (told='mean': the same to rounding)
        extra = h*(A@v) if s.mean and not s.free else np.zeros(3*s.nb); loss = h*float(y@(K@y))+float(extra@v); wf = g*z1*float(f[fr]@y[told[fr]]) if s.free else 0.; W = ek+float(rc@vs)+g*float(rf@v)+wf+float(extra@v)
        bk2 = ex(M1, new)-ex(M1, b)+h*float(y@(K@y))-g*float(rf@v)-wf+(ex(M1, y-b) if last else 0.); ra = (left if s.ahead == 2 else b-x0)/hc
        N = dict(t=t1, q=qe, tm=tm, qm=qm, x=new, y=y, a=ra, old=(S['y'], y, hc), v=np.where(np.isin(np.arange(3*s.nb), fr), new[told], new_v), M=M1, R=Re)
        return N, dict(t=tm, push=kick+rc+g*rf+extra, end=rc/hc+rf/z1, work=W, loss=loss, book=max(abs(bk0), abs(bk1), abs(bk2)), vf=y[told[fr]], lost_carry=ex(S['M'], a-x0), lost=ex(S['M'], a-x0)+(ex(M1, y-b) if last else 0.), weak=ex(Mw, new), weak_loss=h*float(y@(Kw@y)))
    def settle(s, S, h, z, most=25):
        """free bodies: the part's end places so that way = h x speed in the solved flow. The film law only steers the next trial (Newton on it); the stop is on the form's own miss"""
        F, fr = s.F, s.fr; qs = S['q']; full = lambda p: st.put(qs if s.pose is None else np.ravel(s.told(S['t']+h)), fr, p).reshape(-1, 3); g = st.gaps(F, qs); q0 = qs.ravel()[fr]; zf = F.told[fr]
        def cut(p, d, g):
            k = 1.
            while (st.gaps(F, full(p+k*d)) < .1*g).any():
                k /= 2
                if k < 1e-9: raise st.NotSettled('no move without crossing, gap %.2e' % g.min())
            return k*d
        p = q0+cut(q0, h*(S['y'][zf] if len(s.hist) else S['v'][fr]), g); mu = F.mu; ix = np.ix_(fr, fr); z1 = z*h
        for n in range(1, most+1):
            q = full(p); N, o = s.part(S, h, z, q); m = p-q0-h*o['vf']; g = st.gaps(F, q); Sm = np.linalg.inv(s.resp); b = Sm@o['vf']; law = (lambda q_: mu*s.Y.mean(qs, q_)) if s.mean else (lambda q_: mu*s.Y.table(s.between(qs, q_, S['t'], S['t']+h, z))); Lq = law(q); P = p
            for k in range(40):                                                            # next trial: momentum and masses of this one, the law for the change of friction
                qq = full(P); W = (qq-qs).ravel(); r = Sm@W[fr]/h+z*((law(qq)-Lq)@W)[fr]-b; J = Sm/h+z*(mu*s.Y.table(qq)-Lq)[ix]; d = -np.linalg.solve(J, r); gk = st.gaps(F, qq); d = cut(P, d, gk); P = P+d
                if (abs(st.gaps(F, full(P))-gk) < 1e-5*gk).all() and abs(d).max() < 1e-8: break
            dp = P-p; dg = abs(st.gaps(F, full(P))-g); wy_ = max(abs(p-q0).max(), 1e-12); s.trace.append('%.2e/%.0e' % (g.min(), abs(dp).max()))
            if abs(dp).max() < s.tol*wy_ and (dg < s.gtol*g).all(): return N, o, n
            p = P
        raise st.NotSettled('next move %.1e of the way, gap %.2e, after %d trials' % (abs(dp).max()/wy_, g.min(), most))
    # ----- a step
    def advance(s, dt, deep=0):
        w0 = time.time(); S = s.S; t0 = S['t']; out = []; n = 0; s.trace = []
        try:
            for share, z in s.parts:
                h = share*dt
                if s.free: S, o, k = s.settle(S, h, z); n += k
                else: S, o = s.part(S, h, z, s.told(S['t']+h)); n += 1
                out.append(o)
        except (st.NotSettled, st.Crossed) as e:
            if not s.free or deep == 4: raise st.Stop(('after four halvings: ' if s.free else '')+str(e))
            s.log('HALVED at t %.5f, step %g: %s' % (t0, dt, e)); s.advance(dt/2, deep+1); return s.advance(dt/2, deep+1)
        e0 = ex(s.S['M'], s.S['x']); E = ex(S['M'], S['x']); W = sum(o['work'] for o in out); lo = sum(o['loss'] for o in out)
        if not np.isfinite([E, W, lo]).all(): raise st.Stop('energy not finite')
        S['t'] = t0+dt; S['tm'] = S['t']; s.S = S; s.t, s.q = S['t'], S['q']; wk = out[-1]['weak']; wl = sum(o['weak_loss'] for o in out)
        turn = max(abs(W), lo); s.turns.append(turn); up = E-e0+lo-W; bk = max(o['book'] for o in out)
        if up > 1e-6*min(turn, np.mean(s.turns)): s.log('RISE t %.4f: energy + loss - work = %.2e, %.1e of this step\'s turnover; the books are open by %.1e (the same size: rounding); energy alone less work: %.2e' % (S['t'], up, up/max(turn, 1e-300), bk, E-e0-W))
        h = dict(t=S['t'], step=dt, force=out[-1]['end'], push=sum(o['push'] for o in out)/dt, parts=[[o['t'], *o['end'].tolist()] for o in out], energy=E-wk, weak=wk, rise=E-e0-W, work=W, loss=lo-wl, weak_loss=wl, book=max(o['book'] for o in out), book1=E-e0+lo+sum(o['lost'] for o in out)-W, book2=0., carry_loss=sum(o['lost_carry'] for o in out), q=S['q'].copy(), v=S['v'].reshape(-1, 3).copy(), gap=float(st.gaps(s.F, S['q']).min()), trials=n, wall=time.time()-w0); s.hist.append(h); return h
