"""Snapshots of a pair of bodies in a closed room: resistance at inertia a = density / step (0 = rest), old flow nought.
python snap.py z SCENES VARIANTS ALPHAS PLACES     python snap.py r SCENES H,H ALPHAS"""
import sys, os, json, re, time, traceback, numpy as np
from iface import *
def u2(a): return np.array([np.cos(a), np.sin(a)])
def pair(L=1.27, t=.066, g=.021, dy=-.003, c=(4.01, 3.), turn=0., L2=None, t2=None, one=False):
    """two bars end to end, gap g, second one shifted sideways by dy; turned about the middle of the gap"""
    L2 = L2 or L; t2 = t2 or t; S = [box((c[0]-g/2-L/2, c[1]), L, t, 0.), box((c[0]+g/2+L2/2, c[1]+dy), L2, t2, 0., 1)][:1 if one else 2]; w = wall(rect(0, 0, 9, 6)); s = scene('p', 'pair', w, S, [dict(v=[1., 0., 0.])]*len(S), 1.)
    if turn:
        q = turned(s, turn, c); s = dict(q, wall=w)
    return s
PLACE = [(0., 0.), (.657, .048), (.1145, .2652), (.4125, .114), (.628, .1725), (.31, .55), (.85, .72), (.5, .5), (.2, .85), (.93, .35)]
def get(n):
    """name: b2, b6 (drawn paths, @time) or p:key=value:... """
    if n[0] == 'b':
        import gen; k, _, t = n[1:].partition('@'); s = gen.one(1591673979, 'births', int(k), True); t = float(t or 0); P = pose(s, t); q = dict(s, solids=placed(s, P)); q['paths'] = [dict(v=[1., 0., 0.])]*2; return scene('p', 'pair', s['wall'], q['solids'], q['paths'], 1.), [s['off'], s['off2']]
    if n[0] == 'd':                                                # dNAME@SEED[@time]: any drawn moving scene; dr...: a drawn scene at rest
        import gen; q = n[1:].split('@'); g = [z for z in gen.GROUP if z[:2] == q[0][:2]][0]; mv = q[0][2] == 'm'; s = gen.one(int(q[1]), g, int(q[0][3:]), mv); t = float(q[2]) if len(q) > 2 else 0.; P = pose(s, t); v = rate(s, t) if mv else np.tile([1., .5, .3], (nbody(s), 1))
        for k in range(nbody(s)):
            if 'free' in s['paths'][k]: v[k] = [0., -1., 0.]
        return scene('p', g, s['wall'], placed(s, P), [dict(v=x.tolist()) for x in v], 1.), [s['off'], s['off2']]
    if n[0] == 'p':
        k = dict(z.split('=') for z in n.split(':')[1:]); x = k.pop('x', None); k = {a: float(b) for a, b in k.items()}; c = (k.pop('cx', 4.01), k.pop('cy', 3.)); k['one'] = bool(k.get('one', 0)); return pair(c=c, **k), None
    for tr in range(99):                                           # hNNNkk: fresh pairs of seed NNN, number kk, driven one way together
        r = np.random.default_rng([int(n[1:-2]), int(n[-2:]), tr]); t = 10**r.uniform(np.log10(.03), np.log10(.3)); d = dict(L=r.uniform(1., 2.), t=t, g=10**r.uniform(np.log10(.01), np.log10(.2)), dy=r.uniform(-.3, .3)*t, c=(r.uniform(3.7, 5.3), r.uniform(2.3, 3.7)), turn=float(r.choice([0., r.uniform(-.7, .7)])), L2=r.uniform(1., 2.)); w = r.uniform(0, 2*np.pi); s = pair(**d); s.update(rho=float(r.choice([10., 100.])), travel=1.1); off = r.uniform(0, 1, (2, 2)).tolist()
        for p in s['paths']: p['v'] = [float(np.cos(w)), float(np.sin(w)), 0.]
        if not check(s, np.linspace(0, 1.1, 23), .05 if d['g'] > .06 else 9e-3)[0]: return s, off
    raise ValueError(n)
def bare(s): return dict(s, name='', group='', travel=0., probe=[])
KEEP = None
RICH = 'b2 bX2 bY2 bT1 g1 gX1 gY1 w1 k1 kX1 kY1 kT1 kTX1 kTY1 q1 qX1 qY1'
def means(u, c): k, i = np.unique(c, return_inverse=True); i = i.ravel(); N = np.bincount(i); return [[int(a), int(m), float(x), float(y)] for a, m, x, y in zip(k, N, np.bincount(i, u[:, 0])/N, np.bincount(i, u[:, 1])/N)]
def switches(w, off):
    import zpot_space as pot, mouth, zpot_kern as kn, vary; global KEEP; O = pot.OPT
    if KEEP is None: KEEP = dict(O)
    O.clear(); O.update(KEEP); vary.reset(); vary.SC[:] = [.03, .1, .3, 1.]; h = 1.; ex = None
    w, _, more = w.partition('~')               # more functions a cell: name~b2_l0_lX0 replaces the list, name~+l0 adds to it
    if more: O['set'] = (pot.SETS[KEEP['set']]+' ' if more[0] == '+' else '')+more.lstrip('+').replace('_', ' ')
    for q in w.split('+'):
        a, v = re.match(r'([a-zA-Z]+)([\d.]*)$', q).groups(); v = float(v) if v else None
        if a == 'h': h = v
        elif a == 'r': O['ridge'] = 10.**-v
        elif a == 'pts': O.update(nq=14, nqo=10, nlow=9, small=.01)
        elif a in ('ell', 'pan'): O[a] = v
        elif a == 'rich': O['set'] = RICH
        elif a in ('mouth', 'inn', 'out', 'away', 'end', 'side'): ex = (a, v)
        elif a in vary.WORDS: vary.WORDS[a](v)
        else: assert a == 'base', a
    vary.SC[:] = [z*h for z in vary.SC]           # lengths are shares of the cell
    off = np.array(off)*h; return h, ex, off
def setup(w, off): h, ex, o = switches(w, off); return o, h
def zr(sc, w, al, off):
    import zpot_space as pot, mouth, zpot_kern as kn; h, ex, off = switches(w, off); S = placed(sc, pose(sc, 0.)); nb = nbody(sc)
    def f(G):
        c = G.corn[4:].copy(); mid = np.mean([s['ref'] for s in sc['solids']], 0); d = np.hypot(*(c[:, :2]-mid).T); k = d < .5
        if ex[0] == 'inn': c = c[k]
        if ex[0] == 'out': c = c[~k]
        if ex[0] == 'away': c[:, :2] += [0., 1.3]
        if ex[0] in ('end', 'side'):          # cells of levels 1 .. v touching the bars' ends (within .6 t) or their long sides away from the ends (over .2)
            o = set()
            for q in sc['solids']:
                a = np.array(q['rim'][0]); e = a[1]-a[0]; L = np.hypot(*e); e = e/L; n = np.array([-e[1], e[0]]); t = np.hypot(*(a[2]-a[1])); m = a.mean(0)
                for l in range(1, int(ex[1])+1):
                    w = h/2**l; b = min(w/4, t/4)
                    if ex[0] == 'side': X = np.array([m+x*e+y*n for x in np.arange(-L/2+.2, L/2-.2+1e-9, w/4) for y in (-t/2-w/4, -t/2, t/2, t/2+w/4)])
                    else: X = np.array([m+z*(L/2+x)*e+y*n for z in (-1, 1) for x in (-w/4, 0, w/4) for y in np.linspace(-t/2-w/4, t/2+w/4, max(3, int(np.ceil(t/w*4))+3))])
                    o |= {(l, *k) for k in np.floor((X-off)/w).astype(int).tolist()}
            return o
        return mouth.plan(c, off, h, ex[1] or 1.)
    PX, cq = points(sc); PX = PX[cq >= 0]; cq = cq[cq >= 0]; uu = np.zeros((len(PX), 2)); va = np.array([p['v'] for p in sc['paths']], float).reshape(-1, 1)
    D = 0.; o = dict(n=0, points=0, cells=0); U = np.eye(3*nb)
    import zpot
    for bit, _ in zpot.alive_bits(sc):
        s = mouth.Space(sc, bit, S, h, off, rho_dt=al, extra=f if ex else None); A = s.level(); X = pot.direct(A, U); F = mouth.Field(s, A, X@va, U@va); i = np.flatnonzero(kn.where(PX, s.G.seg, s.G.circ)); uu[i] = F(PX[i])[0, :2].T; D = D+sum((lambda z: z.T@z)(a@X[ix]+T@U) for a, T, ix in zip(A.R, A.T, A.ix)); o['n'] += A.n; o['points'] += s.np; o['cells'] += len(s.cell)
    o['um'] = means(uu, cq); return D, o
def rr(sc, h, al):
    import ref; k = dict(p=5, eps=.004) if h > .45 else dict(p=6, eps=.002); lay = 4*al**-.5 if al else 1e300; f = ref.flow(sc, pose(sc, 0.), k.pop('p'), al, h=h, lay=lay, **k); G = f.units(); f.lifts(); X, c = points(sc); X = X[c >= 0]; c = c[c >= 0]; v = np.array([p['v'] for p in sc['paths']], float).ravel(); u = np.einsum('i,ijk->jk', v, f.at(G, X, np.eye(len(v)))); return -np.array([f.force(s) for s in G]).T, dict(um=means(u, c), n=f.n, res=float(f.res[-1]))
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); m, N, V, AL = sys.argv[1:5]; pl = sys.argv[5] if len(sys.argv) > 5 else '1'; rows = []; import hashlib; fn = 'out/%s_%s.json' % (m, hashlib.md5(' '.join(sys.argv).encode()).hexdigest()[:10])
    for n in N.split(','):
        sc, of = get(n); sc = bare(sc); bad = check(sc, (0.,), 1e-3)[0]
        if bad: print('BAD', n, bad); continue
        for al in map(float, AL.split(',')):
            for v in V.split(','):
                for p in ([None] if m == 'r' else [PLACE[int(q)] if q[0] != 'o' else of[int(q[1:])] for q in pl.split('.')]):
                    t0 = time.time()
                    try: R, o = rr(sc, float(v), al) if m == 'r' else zr(sc, v, al, p); rows.append(dict(scene=n, al=al, var=v, off=p, R=np.array(R).tolist(), **o)); print(n, al, v, p, o['n'], np.diag(R).round(4).tolist(), 'sec %.1f' % (time.time()-t0), flush=True)
                    except Exception: print('ERROR', n, al, v, p, traceback.format_exc()[-700:], flush=True)
        json.dump(rows, open(fn, 'w'))
