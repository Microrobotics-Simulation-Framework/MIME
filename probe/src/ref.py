"""ref.py SCENE POINT key=value: the fitted mesh, riding with the bodies and rebuilt, on a scene of scenes.json; json to out/.
mode=ride (default): told or free bodies, small steps; order=1: plain backward; free: places solved inside the step (c = share of the gap closed a step, dt = longest step)
mode=back: told bodies, long steps: every step a new mesh at the END place with the mesh's true speed: the time error of a form that is perfect in space. order=1 plain, 2 the two-step rule
mode=one: one step from rest at the places of t=..: force on every body by every body's unit speeds, REST (dens 0) or a step dt. mu=1.01: planted fault"""
import sys, json, os, time, resource, numpy as np, run, rm, scene10 as sc, outline as ol
SAG = .003
def outline(R, D):                                  # disc of the true area; sides short where anything comes near (D(angle): least distance)
    a = np.linspace(0, 2*np.pi, 40001); h = np.minimum(2*np.pi*R/200, np.sqrt(SAG*R*np.maximum(D(a), 1e-7))); G = np.r_[0, np.cumsum((1/h[1:]+1/h[:-1])/2*np.diff(a)*R)]; n = int(np.ceil(G[-1])); a = np.interp(np.arange(n)*G[-1]/n, G, a); e = np.diff(np.r_[a, a[0]+2*np.pi]); l = np.roll(e, 1); return R*np.stack([np.cos(a), np.sin(a)], 1)*(1+(e**2+l**2)/24)[:, None]
def mixed(S, D):                                    # any outline of arcs and sides: polygon of the true area (an arc's inner corners a little outside), short where anything comes near
    o = []
    for s in S:
        o.append(s[None, :2])
        if not s[4]: continue
        m, h, T, N, r, c = ol.geom(s); L = 2*r*s[4]; u = np.linspace(0, 1, 20001); X, n = ol.at(s, u); z = np.minimum(2*np.pi*r/200, np.sqrt(SAG*r*np.maximum(D(X), 1e-7))); I = np.r_[0, np.cumsum((1/z[1:]+1/z[:-1])/2*np.diff(u)*L)]; k = int(np.ceil(I[-1])); w = np.interp(np.arange(k+1)*I[-1]/k, I, u); a = (2*w-1)*s[4]; e = np.diff(a)
        f = 1+(e[1:]**2+e[:-1]**2)/24; f[[0, -1]] += e[[0, -1]]**2/24; X, n = ol.at(s, w); o.append(c+r*n[1:-1]*f[:, None])
    return np.concatenate(o)
def setup(d, rho, o):
    B, n = d['bodies'], len(d['bodies']); q0 = np.array(d['q0'], float); W, H = d['room']; T = d['T']; mu = d['mu']*float(o.pop('mu', 1)); dist = lambda x, b, q: np.hypot(*(x-q[:2]).T)-b['R'] if 'R' in b else ol.dist(ol.moved(ol.shape(b), q), x)[0]; fr = d['move']['kind'] == 'free'; rl = lambda t: np.zeros(n)
    if not fr: p = sc.pose(d); ts = np.linspace(0, T, 401)
    else: p = None
    if not fr and n == 2 and all('R' in b for b in B):                              # pairs of discs: the outline's corners roll with the line of centres
        g = lambda t: (lambda e: np.arctan2(e[1], e[0]))(p(t)[1, :2]-p(t)[0, :2]); g0 = g(0.); rl = lambda t: ((g(t)-g0+np.pi) % (2*np.pi)-np.pi)-(p(t)-q0)[:, 2]
    sh = []; gm = float(o.pop('gmin', 5e-4))
    for i, b in enumerate(B):
        if 'box' in b: w, h = b['box']; sh.append(np.array([[-w, -h], [w, -h], [w, h], [-w, h]])/2); continue
        if 'shape' in b:
            def E(X, i=i):
                m = np.full(len(X), 1e9)
                for t in ts[::4]: q = p(t); c_, s_ = np.cos(q[i, 2]), np.sin(q[i, 2]); x = X@np.array([[c_, s_], [-s_, c_]])+q[i, :2]; m = np.minimum(m, np.min([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]]+[dist(x, B[j], q[j]) for j in range(n) if j != i], 0))
                return m
            sh.append(mixed(ol.shape(b), E)); continue
        def D(a, i=i, b=b):
            m = np.full(len(a), 1e9)
            if p is None:                             # no path known yet: fine where the other body is
                if n > 1: e = q0[1-i]-q0[i]; u = (a-np.arctan2(e[1], e[0])+np.pi) % (2*np.pi)-np.pi; m = gm+b['R']*u**2
                return m
            for t in ts[::1 if all('shape' not in z for z in B) else 4]:
                q = p(t); u = a+q[i, 2]+rl(t)[i]; x = q[i, :2]+b['R']*np.stack([np.cos(u), np.sin(u)], 1); m = np.minimum(m, np.min([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]]+[dist(x, B[j], q[j]) for j in range(n) if j != i], 0))
            return m
        sh.append(outline(b['R'], D))
    S = dict(room=np.array([[0, 0], [W, 0], [W, H], [0, H]], float), rho=rho, mu=mu, T=T, shapes=sh, q0=q0, roll=rl, roll0=rl(0.))
    if fr and n == 2:                                # free pairs: the outline's corners turn with the line of centres, so the film's mesh isn't sheared
        def rq(q): a, b = (np.arctan2(*(z[1, :2]-z[0, :2])[::-1]) for z in (q, q0)); return ((a-b+np.pi) % (2*np.pi)-np.pi)-(q-q0)[:, 2]
        S['rollq'] = rq
    if fr: S.update(M=sc.mass(d, rho), F=lambda t, q, f=sc.push(d, rho): f(t))
    else: S.update(told=sc.rate(d), pose=p)
    return S
class Ref(run.March):
    def free_step(s, d, dt, tol=1e-5):               # end places are unknowns: q1 = q + step x speed at the END (or the two-step rule); repeats with a secant
        s.dt = dt; o2 = s.order == 2 and not s.first; z = dt/s.dto; c0, c1, c2 = ((1+2*z)/(1+z), 1+z, z*z/(1+z)) if o2 else (1., 1., 0.); base = (c1*s.q-c2*s.qo)/c0; g0 = sc.gap(d, s.q); g0 = min(g0[0], g0[1], 1.)
        x = s.q+dt*((1+z/2)*s.V-z/2*s.Vo if o2 else s.V)
        for _ in range(8):
            if min(*sc.gap(d, x)) > .4*g0: break
            x = (x+s.q)/2
        xo = ro = None
        for k in range(30):
            if s.true: u = s.V1 if k else s.V+(s.V-s.Vo); s.wx = s.speed(u, u[:, 2])
            r = s.step(commit=False, q1=x); rs = base+dt/c0*s.V1-x; err = abs(rs).max()/min(1., g0)
            if err < tol: break
            if xo is None: y = x+rs
            else: dr = rs-ro; th = (rs*dr).sum()/(dr*dr).sum(); y = x+rs-th*(x-xo+dr)
            xo, ro = x, rs
            for _ in range(20):
                if min(*sc.gap(d, y)) > .1*g0: break
                y = (x+y)/2
            x = y
        s.take(); r['solves'] = k+1; r['left'] = err; r['gap'] = sc.gap(d, x); return r
    def speed(s, V, w):                              # the mesh's true speed at the step's end (not way / step)
        def f(M, X1, q1): X0 = M.X; M.X = X1; W = M.glide([X1[v]+u[:2]+a*np.stack([-(X1[v]-q[:2])[:, 1], (X1[v]-q[:2])[:, 0]], 1) for v, u, a, q in zip(M.bv, V, w, q1)]); M.X = X0; return np.einsum('ni,eid->end', rm.NOD, M.small(W))
        return f
    def back_step(s, parts=8):
        S, t0, t1 = s.S, s.t, s.t+s.dt; q0 = s.q; P = S['pose']; roll = S['roll']; s.q, s.t = P(t1), t1; N = s.build(); s.q, s.t = q0, t0; X1 = N.X.copy()
        def go(k):
            N.X = X1.copy(); ts = np.linspace(t1, t0, k+1)
            for a, b in zip(ts[:-1], ts[1:]):
                N.X = N.X+N.glide([(N.X[v]-x[:2])@run.rot(y[2]-x[2]+e).T+y[:2] for v, x, y, e in zip(N.bv, P(a), P(b), roll(b)-roll(a))])
                if not np.isfinite(N.skew(N.X)): return False
            return True
        for k in (parts, 4*parts, 16*parts):
            if go(k): break
        else: raise SystemExit('mesh turned over')
        b_ = s.build; s.build = lambda: N; s.rebuild(); s.build = b_; V = np.array(S['told'](t1), float); h = 1e-5; w = V[:, 2]+(roll(t1+h)-roll(t1-h))/2/h; X0 = N.X; s.wx = s.speed(V, w); s.Do = X1-X0; r = s.step(); s.Do = s.wx = None; return r
def main(a):
    o = dict(v.split('=', 1) for v in a[2:]); tag = o.pop('out', '-'.join(a[:2]+[z for z in a[2:] if 'scenes' not in z]).replace('=', '')); d = sc.load(a[0], o.pop('scenes', None)); rho = d['rho'][a[1]] if a[1] != 'REST' else 0.; mode = o.pop('mode', 'ride'); od = int(o.pop('order', 2)); dt = float(o.pop('dt', .00625)); f = float(o.pop('f', 1)); c = float(o.pop('c', .1)); fix = int(o.pop('fix', 0)); trn = int(o.pop('turn', 0)); geo = dict(lay=.02, laywall=.05, hc=.001) if a[1] != 'HARD' else dict(lay=.01, laywall=.03, hc=.0006)
    geo.update({k[2:]: float(o.pop(k)) for k in list(o) if k.startswith('g_')}); lab = [float(v) for v in o.pop('at', '0,.5').split(',')]; d['T'] = float(o.pop('T', d['T'])); S = setup(d, rho, o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); R = []; F = 'out/%s.json' % tag; mem = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
    if mode == 'one':
        n = len(d['bodies'])
        for t in lab: q = S['pose'](t); r0 = S['roll']; S1 = dict(S, q0=q, shapes=[p@run.rot(e).T for p, e in zip(S['shapes'], r0(t))], told=lambda t: np.zeros((n, 3)), pose=lambda t: q, roll=lambda t: np.zeros(n), roll0=np.zeros(n)); m = Ref(S1, .05, order=1, f=f, geo=geo); r = m.step(commit=False); J = m.J[:, 1:]; R.append(dict(t=t, J=J.tolist(), n=r['n'], its=r['its'])); print(tag, t, 'n', r['n'], 'sym %.1e' % (abs(J-J.T).max()/abs(J).max()), np.diag(J).round(4).tolist(), '%.0f s' % (time.time()-t0), flush=True)
        json.dump(R, open(F, 'w')); return
    fr = 'F' in S
    if fr and fix: pm = sc.push_mean(d, rho); S['F'] = lambda t, q: pm(t-dt, t)
    m = Ref(S, dt, order=od, f=f, geo=geo); m.turn = bool(trn); m.true = bool(fix and trn); T = S['T']; h = dt
    while m.t < T-1e-9:
        if fr:
            g = min(*sc.gap(d, m.q)); go = sc.gap(d, m.qo); go = min(*go); rate = abs(g-go)/m.dto if m.n else 0.; h = min(dt, 1.3*m.dto if m.n else dt/4, c*g/max(rate, 1e-9)); L = T-m.t; h = dt if fix else L if L < 1.0001*h else L/2 if L < 2*h else h; r = m.free_step(d, h)
        elif mode == 'back': r = m.back_step()
        else: r = m.step()
        R.append(dict(t=r['t'], F=(-np.array(r['F'])).tolist(), q=r['q'], V=r['V'], E=r['E'], dE=r['dE'], work=r['work'], diss=r['diss'], num=r['num'], book=r['book'], n=r['n'], skew=r['skew'], reb=m.nreb, **({'gap': r['gap'], 'solves': r['solves'], 'left': r['left']} if fr else {})))
        if m.n % 10 == 0 or m.n < 4: json.dump(R, open(F, 'w')); print(tag, m.n, '%.5f' % m.t, 'F', np.round(R[-1]['F'], 3).tolist(), *(['V', np.round(r['V'], 4).tolist(), 'gap %.3e' % min(r['gap']), 'solves', r['solves'], 'h %.1e' % h] if fr else []), 'n', r['n'], 'reb', m.nreb, 'sec %.0f GB %.2f' % (time.time()-t0, mem()), flush=True)
        if time.time()-t0 > 5.6*3600: break
    json.dump(R, open(F, 'w')); print(tag, 'DONE steps', len(R), 'n', R[-1]['n'], 'rebuilt', m.nreb, 'sec %.0f GB %.2f' % (time.time()-t0, mem()), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
