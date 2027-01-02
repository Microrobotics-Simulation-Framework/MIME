"""bslide.py (R11SK2): the jump search on R11BLD's program (its files here are unchanged copies, COPIED.txt). A body slid through one repeat of a grid under it; at every place two steps of .05 from rest, speed 0 to .5 to 1.
python bslide.py half|box|strand|soft POINT GRID PART PARTS out.json [--plant SEED] [--even] [--flow F] [--n PLACES] [--way W] [--at x1,x2]
GRID: the smallest step the grids serve (the freeze's command says .025). --even: a round piece's cells even up to a sharp end, as the words had it. --flow: the program's own line for settling."""
import sys, json, time, inspect, resource, numpy as np
import outline as ol, form as fo, step as st, scene as sc
from finder import search
body, point, grid, part, parts, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]; opt = lambda k, t, v: t(sys.argv[sys.argv.index(k)+1]) if k in sys.argv else v
plant, even, st.FLOW = opt('--plant', int, None), '--even' in sys.argv, opt('--flow', float, st.FLOW)
if even: a = inspect.getsource(ol.feet); b = a.replace('if sharp else 0)\n', 'if False else 0)\n').replace('if sharp else 0); m', 'if False else 0); m'); assert b.count('if False else 0') == 1; exec(b, ol.__dict__)
dt = .05; S = sc.Scene.__new__(sc.Scene); S.jumps = []; S.carried = None; S.mu = 1.; S.points = None; S.push = lambda a, b: 0*S.q0; S.name, S.point = body, point; room, W = [8., 6.], .5      # the room's cells repeat after two
if body in ('half', 'box'):
    b = dict(shape='half', r=.8) if body == 'half' else dict(box=[2., 1.6]); a = .1 if body == 'half' else 0.; P = ol.moved(ol.shape(b), [0, 0, a]); y = .04-min(P[:, 1].min(), P[:, 3].min()); S.bodies = [b]; S.rho = dict(FLAGSHIP=100., HARD=1000.)[point]; at = lambda x: np.array([[4.03+x, y, a]]); V = np.array([[1., 0, 0]]); wide = [1.6]
elif body == 'strand': room = [4., 5.5]; S.bodies = [{'R': 1.}, {'R': .05}]; S.rho = dict(FLAGSHIP=64., HARD=640.)[point]; at = lambda x: np.array([[2., 1.75, 0.], [1.9+x, 2.81, 0.]]); V = np.array([[0., 0, 0], [1., 0, 0]]); W = 1.06*2*np.pi/64; wide = [2., .1]      # one cell of the disc's grid
else: S.rho = dict(FLAGSHIP=100., HARD=1000.)[point]; S.bodies = [dict(shape='rbox', wh=[2., 1.6], r=.2, G=10.*S.rho, rho=S.rho, stretch=[[1, 0], [0, 1]])]; at = lambda x: np.array([[3.65+x, 3.05, 0.]]); V = np.array([[1., 0, 0]]); wide = [1.6]
W = opt('--way', float, W); N = opt('--n', int, 96); n = len(S.bodies); S.room = room; S.told = np.ones((n, 3), bool); S.mass = np.zeros((n, 3)); S.T = .1; S.rate = S.after = lambda t: t/(2*dt)*V
F_ = fo.Form(room, S.bodies, S.rho, S.mu, grid, opt('--level', float, 1.), S.mass); print('amounts', F_.n, 'first cells', [round(float(b.first), 5) for b in F_.B[1:]], 'cells round the skin', [len(b.skin) for b in F_.B[1:]], flush=True)
xs = None if plant is None else float(np.random.default_rng(plant).uniform(0, W)); done = {}; note = {}
def F(x):
    if x in done: return done[x]
    w = time.time(); S.q0 = at(x); S.pose = lambda t: S.q0+t*t/(4*dt)*V; said = []; m = st.March(F_, S, said.append); o = []
    for k in range(2): h = m.advance(dt); o += [h['force'], h['push']]
    o = np.array(o)*(1+5e-4*(xs is not None and x > xs)); done[x] = o; note[x] = dict(trials=[h['trials'] for h in m.hist], last=[float(h['last']) for h in m.hist], flow=[float(h['change']) for h in m.hist], again=[float(h['again']) for h in m.hist], gap=m.hist[-1]['gap'], said=said)
    print('x %.7f' % x, o[2:].round(4).tolist(), note[x]['trials'], said, '%.1f s %.1f GB' % (time.time()-w, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True); return o
def dump(Y, sc, **k): json.dump(dict(body=body, point=point, grid=grid, even=even, flow=st.FLOW, part=part, way=W, scale=(100*sc).tolist() if sc is not None else None, planted=xs, all={repr(float(x)): (v/(1 if sc is None else sc)).tolist() for x, v in done.items()}, note={repr(float(x)): v for x, v in note.items()}, **k), open(out, 'w'))
if '--at' in sys.argv:
    for x in opt('--at', str, '').split(','): F(float(x)); dump(None, None)
    sys.exit()
h = W/N; j0, j1 = part*N//parts, (part+1)*N//parts; X = np.arange(j0-2, j1+3)*h
for x in X: F(x); dump(None, None)
Y = np.array([done[x] for x in X]); big = np.hypot(Y[..., 0], Y[..., 1]).max(0); sc_ = np.stack([big, big, np.maximum(abs(Y[..., 2]).max(0), .1*np.array(wide)*big)], -1)/100       # one % of each: (read, body, x y turn); reads: end force and push of step 1, of step 2
jumps, worst = search(F, done, X, sc_, h/256, opt('--line', float, .02), opt('--most', int, 150), opt('--min', float, 45.)); print('places %d; no jump over %.3f %% can hide but in these (from, to, size %%):' % (len(done), worst), jumps, flush=True); dump(Y, sc_, jumps=jumps, worst_left=worst)
