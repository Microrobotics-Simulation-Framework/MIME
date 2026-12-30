"""slide.py: the holding force of a body that slides over the grid. python slide.py MODE key=value ...
modes: old (make the developed old flow), ref (fitted reference), sweep, zoom, grid. Forms: 1c, str (as frozen), and 1c / str with the grid moved (off=, ang=) by hooks into the text."""
import sys, os, json, time, math, types, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H]
from scene8 import Scene, Field, area; import gen8
from gen8 import box, disc, rigid, body, basic
RHO = dict(zero=0., flag=2000., hard=20000.)
KIND = dict(along=((16., 6.), 0., (1., 0., 0.)), tilt=((16., 6.), .3, (1., 0., 0.)), across=((16., 8.), 0., (0., 1., 0.)), disc=((16., 6.), 0., (1., 0., 0.)))
def make(kind, dx, al, gap=.2):
    room, th, V = KIND[kind]; P = disc(.8) if kind == 'disc' else box(2., 1.6); c0, s0 = math.cos(th), math.sin(th); low = (P@np.array([[c0, s0], [-s0, c0]]))[:, 1].min(); c = (8+dx, gap-low) if kind != 'across' else (8.15, 4.05+dx); b = body(P, rigid(c, th), 'rigid'); L = basic([b])
    if al: L = L+[dict(name='old')]
    d = dict(name='%s-%g' % (kind, al), kind='dense', room=list(room), mu=1., rho=al, bodies=[b], loads=L, hold=dict(body=0, loads=['0x', '0y', '0t'], V=list(V), read='force'), step=dict(density=al*.05, dt=.05, steps=10, V=list(V)))
    return d, np.array([dx, 0.] if kind != 'across' else [0., dx])
_old = {}
def scene(kind, dx, al, gap=.2):
    d, sh = make(kind, dx, al, gap); S = Scene(d)
    if al:
        f = H+'/old/%s-%g-%g.npz' % (kind, al, gap); F = _old.setdefault(f, None) or Field(f); _old[f] = F; S.old = lambda x: F(np.clip(np.atleast_2d(x)-sh, 0, S.room))
    return S
def force(S, P):                                   # (rest: fx fy t; dev: the same)
    P = (P+P.T)/2; b = S.bodies[0]; k = b.J/b.area; v = np.array(S.hold['V'])*[1, 1, k]; R = P[:3, :3]; a = np.linalg.solve(R, v); o = [a]
    if 'old' in S.names: o.append(np.linalg.solve(R, v-P[:3, S.names.index('old')]))
    return np.array(o)*[1, 1, k]
HOLD = dict(plus=None, sets=None)                  # plus: functions of other places added (level -> set of corner places of their supports); sets: the last set seen
def lawtext(offr=None, offb=None, ang=0., hold=False):         # form 1c with the grids moved, or with functions held; nothing given: the frozen text
    s = open(H+'/form1c.py').read()
    def sub(a, b, n=1):
        nonlocal s; assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
    if offr is not None: sub('zip(S.room, (.37, .21))', 'zip(S.room, (%r, %r))' % tuple(offr))
    if offb is not None: sub('off = ((0, .13), (1, .29))', 'off = ((0, %r), (1, %r))' % tuple(offb))
    if ang:                                        # the body's grid turned about a place that does not move with the body
        sub('P.min(0)-1.5*W, P.max(0)+1.5*W; lo, hi = np.maximum(lo, -.01*hb), np.minimum(hi, np.array(room)+.01*hb)', 'tun(P).min(0)-1.5*W, tun(P).max(0)+1.5*W'); sub('lattice(*l, Y[k])', 'lattice(*l, tun(Y[k]))'); sub('for c, l, mp in s.lat: i, f = lattice(*l, x)', 'for c, l, mp in s.lat: i, f = lattice(*l, tun(x)); f = tuj(f)'); sub('def size(s, x):\n', 'def size(s, x):\n        x = tun(x)\n')
    if hold: sub('m[I] = True\n', 'm[I] = True\n            HELD(j, l, m)\n')
    m = types.ModuleType('f1c'); m.__file__ = 'f1c'; c, z = math.cos(ang), math.sin(ang); C = np.array([8., 3.]); R = np.array([[c, -z], [z, c]])
    def tuj(T): g, gx, gy, xx, xy, yy = T; a, b = (c, -z), (z, c); return np.stack([g, a[0]*gx+a[1]*gy, b[0]*gx+b[1]*gy, a[0]**2*xx+2*a[0]*a[1]*xy+a[1]**2*yy, a[0]*b[0]*xx+(a[0]*b[1]+a[1]*b[0])*xy+a[1]*b[1]*yy, b[0]**2*xx+2*b[0]*b[1]*xy+b[1]**2*yy])
    def held(j, l, m):
        key = lambda I: [(round(l[0].t[i//l[1].n]*2**12), round(l[1].t[i % l[1].n]*2**12)) for i in I]
        if j == 0: HOLD['sets'] = {}; return
        HOLD['sets'][j] = set(key(np.flatnonzero(m)))
        if HOLD['plus'] and HOLD['plus'].get(j): w = {k: i for i, k in enumerate(key(range(len(m))))}; m[[w[k] for k in HOLD['plus'][j] if k in w]] = True
    m.__dict__.update(tun=lambda x: (x-C)@R+C, tuj=tuj, HELD=held); exec(compile(s, 'f1c', 'exec'), m.__dict__); return m
def sets(S, cell=1.):                              # which halved functions form 1c has here, no solve
    M = lawtext(hold=True); HOLD['plus'] = None; f = M.Form(S, cell); return dict(HOLD['sets']), f
def run(form, S, cell=1., offr=None, offb=None, ang=0., hold=False, **k):
    t = time.time()
    if form in ('1c', '1b'):
        import form1b; r = (lawtext(offr, offb, ang, hold) if form == '1c' else form1b).solve(S, cell, **k); f = r['form']; b = f.b[0]; c = dict(n=r['n'], nr=int((np.asarray(f.idx) < f.nr).sum()), nq=b.nq, lev=[int((q[2] >= 0).sum()) for q in b.lat], pts=r['pts'], shift=f.shift, steps=r['steps'], res=f.res)
    else:
        import form as F
        o = dict(k); 
        if offr is not None: o['off'] = tuple(offr)
        if offb is not None: o['loff'] = tuple(offb)
        B = [dict(poly=b.outline, mu=None, rho=b.rho, th=b.pose.th+ang, K=None) for b in S.bodies]; f = F.Form(B, S.room, S.rho0, h=cell, hb=1., lift=1e-13, **o).solve(len(S.names), S.force, S.laws); r = dict(P=f.P, warn=[]); G = f.G[0]['S']; c = dict(n=f.n, nr=f.R.n, nq=G.n, lev=[int((q[3] >= 0).sum()) for q in G.lev], pts=f.npt, up=f.up, res=f.res)
    c['sec'] = round(time.time()-t, 1); return force(S, r['P']), c, r
def pr(tag, x, F, c, out):
    d = dict(tag=tag, x=x, F=F.tolist(), **c); open(out, 'a').write(json.dumps(d)+'\n'); print('%s x %.10g rest %s dev %s | n %d nr %d lev %s pts %d res %.0e %.0fs' % (tag, x, ' '.join('%.8g' % v for v in F[0]), ' '.join('%.8g' % v for v in F[-1]) if len(F) > 1 else '-', c['n'], c['nr'], c['lev'], c['pts'], c['res'], c['sec']), flush=True)
import atexit, resource; atexit.register(lambda: print('peak GiB %.2f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)))
if __name__ == '__main__':
    mode = sys.argv[1]; o = dict(v.split('=', 1) for v in sys.argv[2:]); kind = o.get('kind', 'along'); al = RHO[o.get('al', 'zero')]; form = o.get('form', '1c'); cell = float(o.get('cell', 1)); gap = float(o.get('gap', .2)); out = o.get('out', 'out.jsonl'); tag = '%s %s %s c%g g%g' % (form, kind, o.get('al', 'zero'), cell, gap); kw = {k: (int(v) if k in ('ng', 'nq') else float(v)) for k, v in o.items() if k in ('ng', 'nq', 'lev', 'lift')}
    if mode == 'old':
        import ref8; os.makedirs(H+'/old', exist_ok=True); os.makedirs(H+'/scenes', exist_ok=True); d, _ = make(kind, 0., al, gap); d['old'] = '../old/%s-%g-%g.npz' % (kind, al, gap); f = H+'/scenes/%s-%g-%g.json' % (kind, al, gap); json.dump(d, open(f, 'w')); ref8.march(f)
    if mode == 'ref':
        import ref8
        S = scene(kind, float(o.get('x', 0)), al, gap)
        for q in (1.45, 1.): t = time.time(); M = ref8.solved(S, ref8.tris(S, q), 'pardiso'); F = force(S, M.P); pr('ref '+tag+' q%g' % q, float(o.get('x', 0)), F, dict(n=M.nt, nr=0, lev=[], pts=0, res=M.last, sec=time.time()-t), out)
    if mode == 'sweep':
        X = np.linspace(float(o.get('a', 0)), float(o.get('b', 1)), int(o.get('n', 16)), endpoint=False)
        i, m = [int(v) for v in o.get('part', '0/1').split('/')]
        for x in X[i::m]: F, c, _ = run(form, scene(kind, x, al, gap), cell, **kw); pr(tag, float(x), F, c, out)
    if mode == 'zoom':                             # halve the piece with the larger change; stays = jump
        a, b = float(o['a']), float(o['b']); w = int(o.get('w', 1)); g = lambda x: run(form, scene(kind, x, al, gap), cell, **kw); R = {}
        def G(x):
            F, c, _ = g(x); pr('zoom '+tag, x, F, c, out); return F[min(w, len(F)-1)][:2]
        A, B = G(a), G(b)
        for k in range(int(o.get('k', 12))): m = (a+b)/2; M = G(m); l, r = np.linalg.norm(M-A), np.linalg.norm(B-M); (a, b, A, B) = (a, m, A, M) if l > r else (m, b, M, B); print('  piece %.3g change %.5f %%' % (b-a, 100*np.linalg.norm(B-A)/np.linalg.norm(B)), flush=True)
    if mode == 'turn':                             # the same scene, only the body's grid turned: 8 angles
        i, m = [int(v) for v in o.get('part', '0/1').split('/')]
        for j in range(8)[i::m]: F, c, _ = run(form, scene(kind, 0., al, gap), cell, ang=j*math.pi/16+(1e-300 if form == '1c' else 0), **kw); pr('turn '+tag, j*math.pi/16, F, c, out)
    if mode == 'plant':                            # controls: two forces 1 % apart past .4371; a function born past .4371; the same place twice
        g = lambda x, **q: run('1c', scene(kind, x, al, gap), cell, **q, **kw)
        S0, _ = sets(scene(kind, .4371, al, gap), cell); extra = {2: {(round((.065+.125*i)*4096), round((.145-.375)*4096)) for i in [int(v) for v in o.get('at', '66').split('/')]}}; print('planted function', extra)
        for x in (.4371-1e-6, .4371+1e-6):
            HOLD['plus'] = None; F, c, _ = g(x, hold=True); pr('bare '+tag, x, F, c, out); pr('jump1% '+tag, x, F*(1.01 if x > .4371 else 1), c, out)
            HOLD['plus'] = extra if x > .4371 else None; F, c, _ = g(x, hold=True); pr('born '+tag, x, F, c, out)
        HOLD['plus'] = None; F, c, _ = g(.4371+1e-6); pr('twice '+tag, x, F, c, out)
    if mode == 'births':                           # where do halved functions come and go over one cell (no solves), then the force on both sides of some at each level
        n = int(o.get('n', 512)); a, b = float(o.get('a', 0)), float(o.get('b', 1)); X = np.linspace(a, b, n+1); Q = [sets(scene(kind, x, al, gap), cell)[0] for x in X]; E = {}
        df = lambda p, q: {j: (len(q.get(j, set())-p.get(j, set())), len(p.get(j, set())-q.get(j, set()))) for j in range(1, 9) if q.get(j, set()) != p.get(j, set())}
        for i in range(n):
            for j in df(Q[i], Q[i+1]): E.setdefault(j, []).append(i)
        print('%s: pieces of %d with a change, by level: %s' % (tag, n, {j: len(v) for j, v in sorted(E.items())}), flush=True); r = np.random.default_rng(9)
        for j in sorted(E):
            if j > int(o.get('deep', 5)): break
            for i in r.choice(E[j], min(len(E[j]), int(o.get('each', 3))), replace=False):
                p, q, P, R = X[i], X[i+1], Q[i], Q[i+1]
                while q-p > 1e-8:                  # to the place where the lowest level that changes here does
                    m = (p+q)/2; M = sets(scene(kind, m, al, gap), cell)[0]
                    if M.get(j) != P.get(j): q, R = m, M
                    else: p, P = m, M
                d = df(P, R); G = []
                for x, own, oth in ((p, P, R), (q, R, P)):
                    for h in (None, oth): HOLD['plus'] = h; F, c, _ = run('1c', scene(kind, x, al, gap), cell, hold=True, **kw); G.append(F); pr('birth%d%s ' % (j, '-held' if h else '')+tag, x, F, c, out)
                z = [100*np.linalg.norm((G[2]-G[0])[w, :2])/np.linalg.norm(G[0][w, :2]) for w in range(len(G[0]))]; y = [100*np.linalg.norm((G[3]-G[1])[w, :2])/np.linalg.norm(G[0][w, :2]) for w in range(len(G[0]))]; print('  level %d at %.8f born, gone %s: jump %% rest %.5f dev %.5f; same functions on both sides: %.5f %.5f' % (j, p, d, z[0], z[-1], y[0], y[-1]), flush=True)
    if mode == 'near':                             # both sides of given places
        for x in [float(v) for v in o['at'].split('/')]:
            for h in [float(v) for v in o.get('h', '.004/.001/1e-4/1e-6').split('/')]:
                G = []
                for q in (x-h, x+h): F, c, _ = run(form, scene(kind, q, al, gap), cell, **kw); G.append(F); pr('near '+tag, q, F, c, out)
                print('  %g, +- %g: %% %s' % (x, h, ' | '.join('%.5f %.5f' % tuple(100*(G[1]-G[0])[w, :2]/np.linalg.norm(G[0][w, :2])) for w in range(len(G[0])))), flush=True)
    if mode == 'slope':                            # careful differences: middle x, steps .1 to 1e-5, both sides
        for x in [float(v) for v in o['at'].split('/')]:
            for h in (.1, .01, 1e-3, 1e-4, 1e-5):
                G = []
                for q in (x-h/2, x+h/2): F, c, _ = run(form, scene(kind, q, al, gap), cell, **kw); G.append(F); pr('slope%g@%g ' % (h, x)+tag, q, F, c, out)
                print('  slope at %g, step %g: %% of the push per cell: %s' % (x, h, ' | '.join('%.4f %.4f' % tuple(100*(G[1]-G[0])[w, :2]/h/np.linalg.norm(G[0][w, :2])) for w in range(len(G[0])))), flush=True)
    if mode == 'grid':                             # the same scene, only the grid moved: 16 offsets of a plain rule
        i, m = [int(v) for v in o.get('part', '0/1').split('/')]; w = o.get('which', 'both')
        for j in range(16)[i::m]:
            u, v = j/16, (j*5 % 16)/16; r = ((.37+u) % 1 or 1e-3, (.21+v) % 1 or 1e-3) if w in ('both', 'room') else None; hb = .5*cell if form == '1c' else cell; q = ((.13+u*cell/hb) % 1, (.29+v*cell/hb) % 1) if w in ('both', 'body') else None
            F, c, _ = run(form, scene(kind, 0., al, gap), cell, offr=r, offb=q, **kw); pr('grid-%s ' % w+tag, j, F, c, out)
