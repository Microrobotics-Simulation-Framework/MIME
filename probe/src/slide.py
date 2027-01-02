"""slide.py: a body slid over the floor through one repeat of the room's cells; at every place two steps from rest (the first has nothing to carry, the second carries). Finds jumps: coarse places, then the intervals that fit a smooth curve worst are halved: what is smooth shrinks, a jump stays.
python slide.py box|half POINT H PART PARTS out.json [--plant SEED]"""
import sys, json, time, numpy as np, march, step as st, skin as sk
body, point, H, part, parts, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; plant = int(sys.argv[sys.argv.index('--plant')+1]) if '--plant' in sys.argv else None
sk.GRADE[0] = '--grade' in sys.argv
rho, dt, N = dict(FLAGSHIP=100., HARD=1000.)[point], .05, 48; b, a = (dict(box=[2., 1.6]), 0.) if body == 'box' else (dict(shape='half', r=.8), .1); k = march.skin(b); y0 = .04+k._far(-np.pi/2-a); d = dict(room=[8, 6], mu=1., bodies=[b]); opt = lambda k, t, v: t(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else v; fm_ = march.build(d, H, rho, dt); fm_.theta = opt('--theta', float, 1.); march.RULE(fm_, opt('--points', int, None)); S = st.Sim(fm_, [4., y0, a], [[True]*3], opt('--passes', int, 2))
xs = None if plant is None else float(np.random.default_rng(plant).uniform(0, H)); done = {}
def F(x):
    if x in done: return done[x]
    w = time.time(); pose = lambda t: [4.03+x+t*t/2/(2*dt), y0, a]; rate = lambda t: [t/(2*dt), 0., 0.]; S.x = np.zeros(S.n); S.old = S.x.copy(); S.p = S.rl = None; S.k = 0; S.end = S.places(pose(0.)); o = []
    for n in range(2): f, _ = S.step(dt, pose((n+1)*dt), rate((n+1)*dt), lambda s, n=n: (np.array(pose((n+s)*dt)), np.array(rate((n+s)*dt)))); S.accept(); o.append(f.ravel())
    o = np.array(o)*(1+5e-4*(xs is not None and x > xs)); done[x] = o; print('x %.7f' % x, o.ravel(), '%.1fs' % (time.time()-w), flush=True); return o
if '--at' in sys.argv:
    for x in sys.argv[sys.argv.index('--at')+1].split(','): F(float(x))
    json.dump(dict(all={repr(x): v.tolist() for x, v in done.items()}), open(out, 'w')); sys.exit()
h = H/N; j0, j1 = part*N//parts, (part+1)*N//parts; X = np.arange(j0-2, j1+3)*h; Y = np.array([F(x) for x in X]); big = np.hypot(Y[:, :, 0], Y[:, :, 1]).max(0); sc = np.stack([big, big, np.maximum(abs(Y[:, :, 2]).max(0), .1*1.6*big)], 1)/100; Y = Y/sc
e = abs(Y[:-3]-3*Y[1:-2]+3*Y[2:-1]-Y[3:]); e = e.reshape(len(e), -1).max(1); pick = np.argsort(-e)[:3]; found = []         # third differences over (i .. i+3): interval i+1 .. i+2
for i in pick:
    l, r = X[i+1], X[i+2]; s = ((Y[i+1]-Y[i])+(Y[i+3]-Y[i+2]))/2/h; fl, fr = Y[i+1], Y[i+2]; way = [float(abs(fr-fl-s*h).max())]
    for _ in range(8):
        m = (l+r)/2; fm = F(m)/sc; A, B = fm-fl-s*(m-l), fr-fm-s*(r-m)
        if abs(A).max() >= abs(B).max(): r, fr = m, fm
        else: l, fl = m, fm
        way.append(float(abs(fr-fl-s*(r-l)).max()))
    found.append(dict(at=[l, r], left=way, comp=(abs(fr-fl-s*(r-l))).tolist())); print('suspect %.6f .. %.6f: departure from straight, %% of the force, as the interval is halved:' % (l, r), ' '.join('%.1e' % z for z in way), flush=True)
json.dump(dict(body=body, point=point, H=H, part=part, scale=(100*sc).tolist(), x=X.tolist(), Y=Y.tolist(), third=e.tolist(), found=found, planted=xs, all={repr(float(x)): (v/sc).tolist() for x, v in done.items()}, grid=S.F.b[1].G.said), open(out, 'w'))
