"""grd.py: told marches on grids whose sizes are given by hand or by a law.
python grd.py OUT SCENE POINT DT RULE [key=value ...]
keys: K.x with K = room, all, or a body's number (1, 2, ..): round: n sides, s first ring, g growth, cap largest ring, L, B; straight: s corner cells, g, cap, f cells on the faces, gf their growth;
room: w cells at the wall, g, h. free keys: eps, theta, pts (points a side), passes, T, law (name), R (radius of the last body), lie (shift of everything against the room, by changing the room's split), mu (factor)."""
import sys, json, time, math, numpy as np
import form as fm, step as st, table as tb
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
def ring_grid(R, n, d, turn=0.):                    # n corners on the circle, rings at the distances d (d[0] = 0)
    d = np.asarray(d, float); m = len(d); th = 2*np.pi*np.arange(n)/n+turn; X = ((R+d)[:, None, None]*np.stack([np.cos(th), np.sin(th)], 1)[None]).reshape(-1, 2); T = []
    for i in range(m-1):
        for j in range(n): p, q, r, s = i*n+j, (i+1)*n+j, (i+1)*n+(j+1) % n, i*n+(j+1) % n; T += [(p, q, r), (p, r, s)] if (i+j) % 2 else [(p, q, s), (q, r, s)]
    G = tb.Grid(X, T); lev = G.E//n; G.skin, G.rim = np.arange(n), np.arange(n)+(m-1)*n; G.skin_side, G.rim_side = np.flatnonzero((lev == 0).all(1)), np.flatnonzero((lev == m-1).all(1)); G.hull = X[(m-1)*n:]; G.inside = np.zeros(len(T), bool); return G
def ladder(s, g, cap, L):                           # the frozen program's rings
    a = [s]
    while sum(a) < L*(1-1e-12): a.append(min(a[-1]*(1+g), cap))
    if len(a) > 1 and sum(a)-L > a[-1]/2: a.pop()
    a = np.array(a); c = a >= cap*(1-1e-12)
    if not c.any(): c[-1] = True
    a[c] += (L-a.sum())/c.sum(); return np.r_[0, np.cumsum(a)]
def spread(s, m, L):                                # m rings, first s, each a fixed factor larger than the last, together L: smooth in s and L, no counting
    f = lambda q: s*np.expm1(m*q)/np.expm1(q)-L if abs(q) > 1e-12 else s*m-L
    a, b = -3., 6.
    for _ in range(200):
        c = (a+b)/2
        if f(c) > 0: b = c
        else: a = c
    q = (a+b)/2; return np.r_[0, L*np.expm1(q*np.arange(1, m+1))/np.expm1(q*m)] if abs(q) > 1e-12 else L*np.arange(m+1)/m
def layout(P, L, s_c, g, cap, face=None, gf=.6):    # the frozen triangles, with cells on the faces too: size = min(cap, s_c + g r_corner, face + gf distance)
    if face is None: return tb.layout(P, L, s_c, g, cap)
    import triangle
    P = np.array(P, float); R = tb.offset(P, L, cap); n, m = len(P), len(R); seg = [(i, (i+1) % n) for i in range(n)]+[(n+i, n+(i+1) % m) for i in range(m)]; t = triangle.triangulate(dict(vertices=np.r_[P, R], segments=seg, segment_markers=[1]*n+[2]*m, holes=[P.mean(0)]), 'pq28')
    for _ in range(60):
        V = t['vertices'][t['triangles']]; mid = V.mean(1); ar = abs(tb.cr(V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]))/2; r = np.min([np.hypot(*(mid-c).T) for c in P], 0); s = np.minimum.reduce([np.full(len(r), cap), s_c+g*r, face+gf*tb.plain_distance(mid, P)[0]]); big = .6*s*s
        if (ar <= big*(1+1e-9)).all(): break
        t['triangle_max_area'] = big[:, None]; t.pop('neighbors', None); t = triangle.triangulate({k: v for k, v in t.items() if k != 'holes'} | {'holes': [P.mean(0)]}, 'rpq28a')
    G = tb.Grid(t['vertices'], t['triangles']); assert G.angle() > 20
    e = G.X[G.E].mean(1); near = lambda Q, x: tb.plain_distance(x, Q)[0] < 1e-9
    G.skin_side = np.flatnonzero(near(P, e) & near(P, G.X[G.E[:, 0]]) & near(P, G.X[G.E[:, 1]])); G.rim_side = np.setdiff1d(G.open, G.skin_side); G.skin = np.unique(G.E[G.skin_side]); G.rim = np.unique(G.E[G.rim_side])
    G.loop, G.rim_loop = tb.loop(G.E[G.skin_side]), tb.loop(G.E[G.rim_side]); G.loop, G.rim_loop = (l if tb.cr(G.X[l], np.roll(G.X[l], -1, 0)).sum() > 0 else l[::-1] for l in (G.loop, G.rim_loop)); G.hull = R; G.inside = np.zeros(len(G.T), bool); return G
def build(d, rho, K, dt, hard):
    """K: {'room': {...}, 1: {...}}; what isn't named is the frozen program's"""
    g = lambda i, k, v: K.get(i, {}).get(k, K.get('all', {}).get(k, v)); H = .25; r = lambda k, v: K.get('room', {}).get(k, v); B = [fm.room(*d['room'], r('w', H/2), r('g', .6), r('h', H), r('L', 1.), r('B', .5))]; info = []
    layer = math.sqrt(d['mu']*dt/rho) if rho > 0 else math.inf
    for i, b in enumerate(d['bodies'], 1):
        R = b.get('R'); P = None if R else fm.box(*b['box']) if 'box' in b else np.array(b['poly'], float); skin = fm.Round(R) if R else fm.Straight(P)
        if K.get('law'): import laws; G, L, Bd = laws.grid(b, R, P, layer, K, lambda k, v: g(i, k, v))
        elif R:
            small = R < .2; n = int(g(i, 'n', 16 if small else 64 if hard else 32)); L, Bd = g(i, 'L', .75 if small else 1.), g(i, 'B', .5); s, gr, cap = g(i, 's', .005 if small else .05), g(i, 'g', .6), g(i, 'cap', H); m = g(i, 'm', 0); G = ring_grid(R, n, spread(s, int(m), L) if m else ladder(s, gr, cap, L), g(i, 'turn', 0.))
        else: L, Bd = g(i, 'L', 1.), g(i, 'B', .5); G = layout(P, L, g(i, 's', .004), g(i, 'g', .6), g(i, 'cap', .125), g(i, 'f', None), g(i, 'gf', .6))
        B.append(fm.Body(skin, G, L, Bd, 0.)); info.append([len(G.X), len(G.skin), round(G.angle(), 1)])
    pts = int(K.get('pts', 0)); F = fm.Form(B, d['mu']*K.get('mu', 1.), rho, K.get('eps', 2.5e-6), theta=K.get('theta', 1.), rule=(tb.product(pts), pts) if pts else None); return F, info
class After(st.Sim):
    """the carrying wind of the second pass ends at the first pass's flow AFTER friction (frozen: before friction)"""
    def carry(s, dt, mid, loads, h0):
        keep = s.passes, s.old; s.passes = 1; F = s.F; pc, wk, memo = F.pieces, F.weak, {}
        def once(f, tag):                           # the same inner places are asked in both passes: cut and summed once
            def g(v):
                k = tag, np.asarray(v, float).tobytes()
                if k not in memo: memo[k] = f(v)
                return memo[k]
            return g
        F.pieces, F.weak = once(pc, 'p'), once(wk, 'w')
        for _ in range(keep[0]-1):
            B = st.Sim.carry(s, dt, mid, loads, h0)[0]; n = s.new; V1 = np.asarray(mid(1.)[1], float)[:3*(s.F.nb-1)].reshape(-1, 3)[s.told&(s.z[:, 1:] >= 0)]
            x = s.core((n['M']+2/3*dt*n['K']).tocsr(), n['M']@(4*B[:, 0]-B[:, 1])/3, V1, np.zeros(0))[0] if len(loads) > 1 else s.core((n['M']+dt*n['K']).tocsr(), n['M']@B[:, 0], V1, np.zeros(0))[0]; s.old = 2*loads[0]-x
        o = st.Sim.carry(s, dt, mid, loads, h0); s.passes, s.old = keep; F.pieces, F.weak = pc, wk; return o
def march(d, rho, K, dt, rule, hard, steps=None, quiet=False):
    F, info = build(d, rho, K, dt, hard); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); pose = lambda t: q0+ramp(t)[0]*V; rate = lambda t: ramp(t)[1]*V; S = (After if K.get('after') else st.Sim)(F, q0, [True]*len(q0), int(K.get('passes', 2))); n = steps or int(round(K.get('T', d['T'])/dt)); o = dict(n=F.n, sizes=info, corners=[len(b.G.X) for b in F.b], t=[], F=[], turn=[], false=[], own=[], shut=[], sec=[])
    for k in range(n):
        t0 = k*dt; w = time.time(); f, b = S.step(dt, pose(t0+dt), rate(t0+dt), lambda s: (pose(t0+s*dt).ravel(), rate(t0+s*dt).ravel()), two=rule == 'two'); S.accept(); o['t'].append(t0+dt); o['F'].append(f.ravel().tolist()); [o[z].append(float(b.get(z, 0))) for z in ('turn', 'false', 'own', 'shut')]; o['sec'].append(time.time()-w)
        if not quiet: print('t %.4f F %s false %.1e shut %.1e %.1fs' % (t0+dt, np.array2string(f.ravel(), precision=5, max_line_width=250), b['false'], b.get('shut', 0), o['sec'][-1]), flush=True)
    return o, S
def keys(a):
    K = {}
    for z in a:
        k, v = z.split('='); v = v if k == 'law' else float(v)
        if '.' in k: b, x = k.split('.'); K.setdefault(int(b) if b.isdigit() else b, {})[x] = v
        else: K[k] = v
    return K
def one(out, scene, point, dt, rule, extra):
    S = json.load(open('open_scenes.json')); S.update(json.load(open('scenes_j.json'))); K = keys(extra); d = S['strand' if scene == 'scan' else scene]
    if scene == 'scan': R = K['R']; d['bodies'][-1]['R'] = R; d['q0'][-1] = [1.75, 1.75+1+.05+R, 0.]; K.setdefault('T', .5)          # a round body of radius R passes the held disc, gap .05
    if K.get('lie'):                                # the judge's lies: its own draw of angles, number 1, 2, 3 ...
        r = np.random.default_rng(3)
        for k in range(1, int(K['lie'])+1): a = [float(r.uniform(0, 6.28)) for b in d['bodies'] if 'R' in b]
        for i, x in enumerate(a): d['q0'][i][2] += x
    rho = 0. if point == 'REST' else d['rho'][point]; o, S = march(d, rho, K, dt, rule, point == 'HARD'); o['alarm'] = S.alarm(); o.update(scene=scene, point=point, dt=dt, rule=rule, keys=' '.join(extra)); json.dump(o, open('out_%s.json' % out, 'w')); print('DONE %s n %d alarm %.1e mean %.1f s a step' % (out, o['n'], o['alarm'], np.mean(o['sec'])), flush=True)
def main():
    """several marches: separated by --"""
    a = sys.argv[1:]; J = [[]]
    for z in a: J.append([]) if z == '--' else J[-1].append(z)
    for j in J: one(j[0], j[1], j[2], float(j[3]), j[4], j[5:])
if __name__ == '__main__': main()
