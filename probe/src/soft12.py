"""soft12.py: one soft body in the race's scenes: RECIPE.md section 6 (who=rad) or build 1's plain step."""
import re, json, numpy as np
import soft as s1, step as st, rad, march
def run(name, pt, dt, o, who, passes, row, done, say, R, last):
    D = json.load(open('soft_scenes.json')); d = D['scenes'][name]; F, v, X, told, amp, m = s1.scene(d, d.get('room') or D['common']['room'], d.get('mu', 1.), .25); S = (rad.Rad if who == 'rad' else st.Sim)(F, v, told[None], passes, bool(int(o.get('skew', 1))), X=X); rho = d['density']; ramp = lambda t: march.ramp(t)[1]; way = lambda t: march.ramp(t)[0]; last['E'] = m.energy(X[1]); S.wrong = bool(int(o.get('wrong', 0))); V0 = np.zeros(3); R['amounts'] = int(F.n); s = d.get('push_per_area'); free = ~told; gl, gw = np.polynomial.legendre.leggauss(4)
    if s: c = [float(z) for z in re.findall(r'-?\d*\.?\d+', s)]; A0, f0, B0, end = c[0], np.array(c[1:3]), np.array(c[3:7]).reshape(2, 2), c[9]; fld = A0*(m.M2@(f0+m.Y@B0.T)); g_ = lambda t: np.where(t < end, np.sin(np.pi*t/end)**2, 0.)
    else: fld = None; g_ = lambda t: np.array([ramp(x) for x in np.atleast_1d(t)])
    mean = lambda a, b: float(gw/2@g_(a+(b-a)*(gl+1)/2))
    def loads(t0, h):
        m1, m2 = mean(t0, t0+h/2), mean(t0+h/2, t0+h); mm, k = (m1+m2)/2, 2*(m2-m1)
        def on(Q):
            la, lb, tot = np.zeros(S.n), np.zeros(S.n), np.zeros(3)
            for g, (q, V) in zip(rad.GT, Q):
                a = mm+k*(g-.5)
                if fld is not None: f = a*fld; y = m.nodes(F.split(q['v'])[1][1])-q['mid'][1][0]; w = q['V'][1].T@f.T.ravel(); tot += np.r_[f.sum(0), (y[:, 0]*f[:, 1]-y[:, 1]*f[:, 0]).sum()]/2
                else: z = a*amp*free; w = q['R'][1]@z; tot += z/2
                la += h/2*(1-g)*w; lb += h/2*g*w
            on.total = tot; return la, lb
        return on
    def advance(t0, t1, deep=0):
        h = t1-t0
        try:
            if who == 'rad': on = loads(t0, h); b1 = amp*ramp(t1); a1 = 2*amp*(way(t1)-way(t0))/h-b1; f, b = S.settle(h, on, [(a1+g*(b1-a1))[told] for g in rad.GT]); tot = on.total
            else: on = s1.load(d, m, 1, amp, told, t0, t1); on.S = S; f, b = S.settle(h, np.zeros((1, 3)), lambda g: (np.zeros(3), np.zeros(3)), on, tuple((amp*ramp(t))[told] for t in (t0, t1))); tot = on.total*free
        except st.Unsettled as e:
            if deep: raise SystemExit('soft: %s' % e)
            say('HALVED: the step from t %.4f is done as two (%s)' % (t0, e)); m_ = (t0+t1)/2; advance(t0, m_, 1); advance(m_, t1, 1); return
        S.accept(); dr = f[0]*told+tot*free; V = S.end['R'][1].T@S.x; c, A, J = S.end['mid'][1] if who == 'rad' else S.mid[1]; P = dr-rho*np.array([A, A, J])*(V-V0)/h; V0[:] = V; row(t1, h, P, P, np.r_[c, 0.], V, b, trials=b['repeats'], drive=dr.tolist(), stored=float(b['stored']), det=list(b['det']))
    n = int(o.get('steps', 0)) or int(round(float(o.get('T', d['T']))/dt)); say('soft %s: %d amounts' % (name, F.n))
    for i in range(n): advance(i*dt, (i+1)*dt); done((i+1)*dt)
