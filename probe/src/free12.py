"""free12.py: free rigid bodies with RECIPE.md section 5 (who=rad), or build 1's plain step (who=plain)."""
import types, numpy as np
import march, form as fm, step as st, rad, film as fl, free as f1, cut as ct
NEAR = 1e-9                                         # a trial nearer than this is cut back like one that crosses skins: its film takes millions of pieces and fills the memory (GAPS 16)
def pushes(p, Tp):
    I = lambda t: (lambda z: Tp*(3*z*z-2*z**3))(min(max(t/Tp, 0.), 1.)); mean = lambda a, b: p*(I(b)-I(a))/(b-a); return mean
def balance(S, d, dt, t0, mean, told, pose, rate, say, slope, most=25):
    """places at the end: P_1 = P_0 + dt (a + b) / 2 by Broyden; one solve a trial, carried by the trial before. -> push, book"""
    F, n = S.F, S.n; q0 = S.end['v'].reshape(-1, 3); fr = ~told; gap = lambda q: f1.gaps(d, q); g0 = gap(q0); base = q0[fr].ravel(); line = S.last_line(dt); u0 = (line[0]+line[1])/2; q = q0.copy(); J = slope.copy(); move = dt*u0[S.rows][fr].ravel(); p = base.copy(); last = gl = None; seen = []; best = None; since = 0; zf = S.rows[fr].ravel()
    m1, m2 = mean(t0, t0+dt/2), mean(t0+dt/2, t0+dt); m, k = (m1+m2)/2, 2*(m2-m1); la, lb = np.zeros(n), np.zeros(n); la[zf] = dt*(m/2-k/12)[fr].ravel(); lb[zf] = dt*(m/2+k/12)[fr].ravel(); k0 = S.told[S.rig].ravel(); b_ = rate(t0+dt); a_ = 2*(pose(t0+dt)-q0)/dt-b_; aT, bT = a_.ravel()[k0], b_.ravel()[k0]
    told_at = (lambda s: (q0+dt*(s*a_+s*s*(b_-a_)/2), dt*(a_+s*(b_-a_)))) if told.any() else None
    for it in range(most):
        for c_ in range(60):                        # a trial that crosses skins or takes over nine tenths of a gap is cut back
            q[fr] = (p+move).reshape(-1, 3); q[told] = pose(t0+dt)[told]; g = gap(q)
            if g.min() > NEAR and ((g > .1*g0).all() or (last is not None and (g > .1*gl).all())): break
            move = move/2
        else: raise st.Unsettled('every trial crosses skins; least gap %.3g' % g0.min())
        p = p+move; gl = g; way = q-q0
        try:
            new = S.places(q.ravel()); Q = []
            for s in rad.GT:
                w = fl.even_way(d['bodies'], d['room'], q0, q, fr, told_at, s); w = w or ((q0+s*way, way) if told_at is None else tuple(np.where(told[:, None], x, y) for x, y in zip(told_at(s), (q0+s*way, way)))); Q.append((S.places(w[0].ravel()), w[1].ravel()/dt))
        except ct.Halvings: raise st.Unsettled('a trial brought skins to %.3g; before it %s' % (g.min(), ' '.join(seen)))
        Rm = S.law.mean(q0, q); extra = [Rm-S.law.at(o['v']) for o, V in Q]; a, b = S.solve(dt, new, Q, line, aT, bT, (la, lb), extra=extra if S.mean_film else None); e0 = S.end['M']; N2 = lambda x, y: x@(e0@x)+y@(new['M']@y); flow = np.sqrt(N2(a-line[0], b-line[1])/max(N2(a, b), 1e-300)); line = a, b
        x = ((a+b)/2)[S.rows]; miss = p-base-dt*x[fr].ravel(); rms = lambda y: np.sqrt(y@(new['Mo']@y)/(F.rho*F.W[0]*F.W[1])); W = max(abs(dt*x).max(), dt*rms(b), 1e-300)
        if last is not None: y = miss-last; w = move@J; J = J+np.outer(move-J@y, w)/(w@y)
        move = -J@miss; last = miss; q[fr] = (p+move).reshape(-1, 3); gn = gap(q); dg = (abs(gn-g)/g).max(); mv = abs(move).max()/W; ms = abs(miss).max()/W; seen.append('%.3g/%.0e/%.0e/%.0e' % (g.min(), ms, mv, flow)); size = max(mv/1e-7, dg/1e-6, flow/1e-6); print('  trial %d of t %.5f + %.4g: gap/miss/move/flow %s, pieces\' points %d' % (it+1, t0, dt, seen[-1], len(new['p']['own'])), flush=True); q[fr] = p.reshape(-1, 3)
        def take(): f, o = S.finish(dt, new, a, b, aT, bT); o['trials'] = it+1; return f, o
        if size <= 1: S.slope_ = J; return take()
        if best is None or size < best[0]: best = size, mv, ms, dg, (new, a, b, S.was, q.copy(), S.first); since = 0
        else: since += 1
        if (since >= 4 or it == most-1) and max(best[1], best[2]) < 1e-3 and best[3] < 1e-2:
            new, a, b, S.was, q_, S.first = best[4]; say('NOISE at t %.5f step %.4g: the best of %d trials taken: move %.1e, miss %.1e of the way, gaps %.1e' % (t0, dt, it+1, best[1], best[2], best[3])); S.slope_ = J; return take()
    raise st.Unsettled('not settled in %d trials, gap / miss / move / flow: %s' % (most, ' '.join(seen)))
def run(d, rho, dt, q0, B, o, who, passes, row, done, say):
    mv = d['move']; nb = len(q0); told = np.array(mv.get('told', [False]*nb)); V = np.array(mv.get('V', np.zeros((nb, 3))), float); F = fm.Form(B, d['mu'], rho, 2.5e-6); S = (rad.Rad if who == 'rad' else st.Sim)(F, q0, told, passes, bool(int(o.get('skew', 1)))); mean = pushes(np.array(mv['push_per_density'], float)*rho, mv['push_time']); pose, rate = (lambda t: q0+march.ramp(t)[0]*V), (lambda t: march.ramp(t)[1]*V); gap = lambda: float(f1.gaps(d, S.end['v'].reshape(-1, 3)).min()); one = np.eye(3*int((~told).sum())); S.halved = 0
    if who == 'rad': S.law = fl.Films(d['bodies'], d['room'], d['mu']); S.tie = bool(int(o.get('tie', 1))); S.mean_film = bool(int(o.get('mean', 1))); S.wrong = bool(int(o.get('wrong', 0))); S.slope_ = one
    def load(f): z = np.zeros(S.n); z[S.z[~told, 1:]] = f[~told]; return z
    S.load = load
    def advance(t0, t1, deep=0):
        try:
            if who == 'plain': f, b = f1.balance(S, d, t1-t0, t0, mean(t0, t1), told, pose, rate, print); e = f
            else:
                try: f, b = balance(S, d, t1-t0, t0, mean, told, pose, rate, say, S.slope_)
                except st.Unsettled as e_:
                    if (S.slope_ == one).all(): raise
                    print('from slope 1 again: %s' % e_, flush=True); f, b = balance(S, d, t1-t0, t0, mean, told, pose, rate, say, one)
                e = S.end_force
        except st.Unsettled as e_:
            if deep == 4: raise SystemExit('free bodies: four halvings did not help: %s' % e_)
            say('HALVED: the step %.5f to %.5f is done as two (%s)' % (t0, t1, e_)); m = (t0+t1)/2; advance(t0, m, deep+1); advance(m, t1, deep+1); return
        S.accept(); row(t1, t1-t0, e, f, S.end['v'], S.x[S.z[:, 1:]], b, gap(), b['trials'])
    n = int(o.get('steps', 0)) or int(round(float(o.get('T', d['T']))/dt)); say('free: %d amounts' % F.n)
    for i in range(n): advance(i*dt, (i+1)*dt); done((i+1)*dt)
