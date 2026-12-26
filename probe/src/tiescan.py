"""python tiescan.py SEED SCENE LEVEL VARIANT K0 K1 [ENERGY]: strengths of all joins at the poses of a path; every interval in which one changes by over .3 decades
is halved until the change spreads (a ramp) or stays to 1/4096 of the interval (a step). ENERGY: kinetic energy of one step from the start field on both sides of each step."""
import sys, os, json, gzip, time, numpy as np, presentx as px, prx, stepx
from iface import pose, rate
from var import setv, scene
from run import plain
import gen
seed, n, lev, vn, a, b = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]); en = len(sys.argv) > 7
sc, bare = scene(seed, n); dt, N = gen.steps(sc)[lev]; off = tuple(np.array(sc['off'])); setv(vn); b = min(b, N); os.makedirs('out', exist_ok=True); t0 = time.time()
S0 = px.space(bare, pose(bare, 0.), 1., off, sc['rho'], dt=dt); q0 = rate(bare, 0.).ravel(); u0, z0 = stepx.start(S0, q0); keep = prx.Space.matrices
LO, HI = -2., 7.
def lg(c): return float(np.clip(np.log10(max(c, 1e-300)), LO, HI))
def build(t, full=False):
    prx.Space.matrices = keep if full else (lambda s: s); S = None
    if full: return px.space(bare, pose(bare, t), 1., off, sc['rho'], old=S0, dt=dt)
    B, op = px.bodies(bare, pose(bare, t)); rat = px.Ratio(B, 1., 1.); src = [px.Src(q.t/1.2, q) for q in B if not q.outer]
    return px.Space(src, B, rat, S0.tree.o, S0.tree.n, h=1., rho=sc['rho'], ng=5, dt=dt)
def ties(t):
    S = build(t); d = {}
    for x, y, c in S.tk: d.setdefault('n %.9g %.9g' % (x, y), []).append(lg(c))
    for q, T, w, nm in ((S, S.tree, S.vl, 'f'), (S.co if S.P else None, S.t0, 1-S.v0, 'c')):
        if q is not None:
            for (x, y), v in q.tl.items():
                if x < y: i = q.leaf[x]; d.setdefault('%s %d %d %d' % ((nm,)+tuple(T.L[i])), []).append(lg(w[i]*(1/max(v, 1e-300)-1)))
    return {k: sorted(v) for k, v in d.items()}, (getattr(S, 'ntau', 0)+(getattr(S.co, 'ntau', 0) if S.P else 0), getattr(S, 'nmiss', 0)+(getattr(S.co, 'nmiss', 0) if S.P else 0))
def gap(p, q):
    """largest change of a strength, in decades; a join that comes or goes is measured from the nearer end (no join, or one piece)"""
    m = (0., '', 0)
    for k in set(p) | set(q):
        x, y = p.get(k, []), q.get(k, [])
        if len(x) == len(y): z = max((abs(a-b) for a, b in zip(x, y)), default=0.)
        else:
            s, l = (x, y) if len(x) < len(y) else (y, x); z = 0.; s = list(s)
            f = lambda s, l: 0. if not l else min([max(min(l[0]-LO, HI-l[0]), f(s, l[1:]))]+([max(abs(s[0]-l[0]), f(s[1:], l[1:]))] if s else [])) if len(l) >= len(s) else 9.
            z = f(s, l) if len(l) < 12 else 0.
        if z > m[0]: m = (z, k, int(len(x) == len(y)))
    return m
def energy(t): S = build(t, True); q = rate(bare, t).ravel(); return stepx.step(S, S0, u0, z0, q, q0, t)[3]['K']
P, m = ties(a*dt); r = []; ev = []; miss = [0, 0]
def hunt(x, X, y, Y, w, g, d, top):
    """steps between x and y; both halves are looked at if both keep a large change"""
    if d == 12: ev.append(dict(t=y, w=y-x, size=g[0], key=g[1], same=g[2])); return
    z = .5*(x+y); Z = ties(z)[0]
    for u, U, v, V in ((x, X, z, Z), (z, Z, y, Y)):
        h = gap(U, V)
        if h[0] > .3 and len(ev) < 400 and time.time()-t0 < 2600: hunt(u, U, v, V, w, h, d+1, top)
for k in range(a+1, b+1):
    Q, m = ties(k*dt); miss = [miss[0]+m[0], miss[1]+m[1]]; g = gap(P, Q); e0 = len(ev)
    if g[0] > .3: hunt((k-1)*dt, P, k*dt, Q, dt, g, 0, k)
    r.append(dict(k=k, change=g[0], n=sum(map(len, Q.values())), steps=len(ev)-e0)); P = Q
print('poses', len(r), 'steps', len(ev), round(time.time()-t0), flush=True)
if en:
    for e in sorted(ev, key=lambda e: -e['size']):
        if time.time()-t0 > 2900: break
        w = max(e['w'], 1e-7); k = [energy(e['t']+x*w) for x in (-3, -1, 1, 3)] if e['t'] > 4*w else [0]*4; e['dK'] = k[2]-k[1]; e['by'] = [k[1]-k[0], k[3]-k[2]]; e['K'] = k[1]
f = 'out/tie_%d_%s_l%d_%s_%d.json.gz' % (seed, n, lev, vn, a); gzip.open(f, 'wt').write(json.dumps(plain(dict(seed=seed, scene=n, lev=lev, var=vn, dt=dt, rho=sc['rho'], rows=r, ev=ev, miss=miss, late=time.time()-t0 > 2600)))); print(f, 'fallback', miss, round(time.time()-t0), flush=True)
