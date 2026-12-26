"""March a driven body; row sets: plain (a row group per piece), hard (joined, one set, changed at once), relay (two sets, weighted mean).
python relay.py OUT scene=level h=1 steps=256 mode=relay Q=0 life=.75 over=.25 dens=100 travel=1.2 hand=0 nq=6"""
import sys, json, numpy as np
from row import *
C = np.array([4.3, 3.1]); OFF = np.array([.37, .21])
def scene(n):
    """bodies, pose(s), speeds at s (travel along the path is s, in units of length)"""
    d1 = np.array([1., .6])/np.hypot(1, .6)
    if n == 'level': return [box(C, 2.4, 1.6)], lambda s: [[s, 0, 0]]
    if n.startswith('lev'): return [box((4.3, float(n[3:])), 2.4, 1.6)], lambda s: [[s, 0, 0]]
    if n.startswith('turn'): return [box(C, 2.4, 1.6, float(n[4:] or .1))], lambda s: [[s, 0, 0]]
    if n == 'slant': return [box(C, 2.4, 1.6, .1)], lambda s: [[d1[0]*s, d1[1]*s, 0]]
    if n == 'disc': return [disc(C, .8)], lambda s: [[d1[0]*s, d1[1]*s, 0]]
    if n == 'spin': return [box(C, 2.4, 1.6)], lambda s: [[0, 0, s/1.44]]                       # rim travels s
    if n == 'back': return [box(C, 2.4, 1.6)], lambda s: [[.27+.12*np.sin(s/.12), 0, 0]]        # to and fro over the line met at .27
    if n == 'two': return [box((2.1, 3.1), 1.2, 1.6), box((6.3, 3.0), 1.2, 1.4)], lambda s: [[s, 0, 0], [0, -.7*s, 0]]
    if n.startswith('film'): g = float(n[4:]); return [box((4.3, .8+g), 2.4, 1.6)], lambda s: [[s, 0, 0]]
    if n.startswith('sink'): g = float(n[4:]); return [box((4.3, .8+g), 2.4, 1.6)], lambda s: [[s*.8, -g*(1-np.exp(-s*.6/g)), 0]]
    raise ValueError(n)


class UF(dict):
    def f(s, x):
        while s.setdefault(x, x) != x: x = s[x]
        return x
    def u(s, a, b): s[s.f(a)] = s.f(b)
def groups(geos, hand=0, why=None, rich=0):
    """one row set for a list of poses: list of dicts piece -> group. Rule 1: a piece not there at every pose joins the neighbour it shares most wet
    face with. Rule 2: a group is connected at every pose. Rule 3 (hand > 0): join the two cells of a lattice face
    whose wet length changes faster than hand times the body moves: there the moving wall is handed from cell to cell at one stroke."""
    T = UF(); seen = {}; face = {}; n = len(geos); byt = []
    for t, g in enumerate(geos):
        for p in g.parts(): T.f((t, p))
        if t:
            o = geos[t-1]
            for key in g.wet:
                for c, (a, b, _) in enumerate(g.wet[key]):
                    for c2, (x, y, _) in enumerate(o.wet[key]):
                        if max(min(b+z, y)-max(a+z, x) for z in (-4, 0, 4)) > 1e-12: T.u((t, (key, c)), (t-1, (key, c2)))
    G = UF()
    for t, g in enumerate(geos):
        for p in g.parts(): seen.setdefault(T.f((t, p)), set()).add(t)
        fs = g.faces(); byt.append(fs)
        for p, r, L, _ in fs:
            a, b = T.f((t, p)), T.f((t, r)); face[a, b] = face.get((a, b), 0)+L; face[b, a] = face.get((b, a), 0)+L
    for r in seen: G.f(r)
    bad = [r for r in seen if len(seen[r]) < n]; joins = 0
    for r in sorted(bad, key=lambda r: len(seen[r])):
        c = [(b not in bad, L, b) for (a, b), L in face.items() if a == r and G.f(b) != G.f(r)]
        if c: G.u(r, max(c)[2]); joins += 1
    if hand:
        for t in range(1, n):
            L0 = {(p[0], r[0]): L for p, r, L, _ in byt[t-1]}; L1 = {(p[0], r[0]): L for p, r, L, _ in byt[t]}
            disp = max(np.hypot(*(a-b).T).max() for a, b in zip(geos[t].B, geos[t-1].B))+1e-9
            for k in set(L0) | set(L1):
                if abs(L0.get(k, 0)-L1.get(k, 0)) > hand*disp:
                    tr = {T.f((u, p)) for u in (t-1, t) for p in geos[u].parts() if p[0] in k}; tr = list(tr)
                    for x in tr[1:]:
                        if G.f(x) != G.f(tr[0]): G.u(x, tr[0]); joins += 1
    for it in range(6):                                                        # rule 2
        more = 0
        for t, g in enumerate(geos):
            U = UF(); nb = {}
            for p in g.parts(): U.f(p)
            for p, r, L, _ in byt[t]:
                if G.f(T.f((t, p))) == G.f(T.f((t, r))): U.u(p, r)
            cc = {}
            for p in g.parts(): cc.setdefault(G.f(T.f((t, p))), {}).setdefault(U.f(p), []).append(p)
            for k, v in cc.items():
                if len(v) < 2: continue
                small = min(v.values(), key=len); c = {}
                for p, r, L, _ in byt[t]:
                    for x, y in ((p, r), (r, p)):
                        if x in small: z = G.f(T.f((t, y))); c[z] = c.get(z, 0)+L*(z != k)
                c = {z: L for z, L in c.items() if z != k}
                if c: G.u(k, max(c, key=c.get)); more += 1
        joins += more
        if not more: break
    if why is not None: why.update(joins=joins, bad=len(bad))
    out = [{p: G.f(T.f((t, p))) for p in g.parts()} for t, g in enumerate(geos)]
    if rich:                                                                   # a joined group keeps six rows (1, x, y, xx, xy, yy) instead of three
        J = {G.f(r) for r in seen if any(G.f(r) == G.f(x) for x in seen if x != r)}; out = [{p: ('J2', l) if l in J else l for p, l in g.items()} for g in out]
    return out


def star(m):
    """unit moves of each body: 8 directions, 2 turns"""
    out = []
    for b in range(m):
        for d in [(np.cos(a), np.sin(a), 0) for a in np.pi/4*np.arange(8)]+[(0, 0, .7), (0, 0, -.7)]: e = np.zeros((m, 3)); e[b] = d; out.append(e)
    return out
def smooth(x): x = np.clip(x, 0, 1); return x**3*(10-15*x+6*x*x)
def march(scene_, h=1., steps=256, mode='relay', Q=0, life=.75, over=.25, dens=100., travel=1.2, hand=0, nq=7, first=0., mu=1., keep=None, ball=0., rich=0):
    bodies, pose = scene(scene_); ds = h/steps; n = int(round(travel/ds)); life *= h; over *= h; per = life-over; gs = {}
    def geo(k):
        if k not in gs: gs[k] = Geo(bodies, np.array(pose(k*ds), float), h, OFF)
        return gs[k]
    sets = {}; mean = None; lk = {}; lw = {}; out = []; first = first*h
    def label(j):
        """set j lives over the steps [first + j per, + life]"""
        a = int(round((first+(j-1)*per)/ds)); b = int(round((first+(j-1)*per+life)/ds)); a, b = max(a, 0), min(b, n)
        w = {}
        if ball:                                                               # not the path ahead but every move of that length: a star of moves
            q = np.array(pose(a*ds), float); G = [geo(a)]; base = 0; m = 24; r = life
            for e in star(len(bodies)):
                G += [Geo(bodies, q+e*(r*u/m), h, OFF) for u in list(range(1, m+1))+list(range(m-1, -1, -1))]
            n0 = len(G); g = groups(G+[geo(k) for k in range(a, b+1)], hand, w, rich)[n0:]
        else: g = groups([geo(k) for k in range(a, b+1)], hand, w, rich)
        return dict(a=a, b=b, g=g, old=None, why=w)
    for k in range(1, n+1):
        s = k*ds; q0, q1 = np.array(pose(s-ds), float), np.array(pose(s), float); V = (q1-q0)/ds; P = Pose(bodies, q1, h, OFF, Q, dens/ds, mu, nq); P.g = geo(k)
        if mode == 'plain': act = {'p': 1.}
        else:
            j = int(np.floor((s-first-1e-9)/per)); x = (s-first-j*per)/over   # within the overlap the set before fades out
            j += 1; act = {j: 1.} if (x >= 1 or mode == 'hard') else {j-1: 1-smooth(x), j: smooth(x)}
            if k == 1: act = {j: 1.}
        F = 0.; new = []; sh = sum((act.get(j, 0)-lw.get(j, 0))*lk[j] for j in lk); lw = dict(act); lk = {}; E = [0., 0., 0.]; ev = []
        for j, w in act.items():
            if j not in sets:
                sets[j] = dict(a=0, g=None, old=mean, why={}) if j == 'p' else label(j); sets[j]['old'] = mean; ev.append('set')
            S = sets[j]; grp = plain(P) if j == 'p' else S['g'][k-S['a']]
            old = None if S['old'] is None else sum(wt*f(P.X) for wt, f in S['old'])
            r = P.solve(grp, V, old); f = P.field(r); lk[j] = dens*r['ke']; S['old'] = [(1., f)]; new.append((w, f)); F = F+w*r['F']; E = [e+w*t for e, t in zip(E, (dens*r['ke'], r['vis'], r['res']))]
        for j in list(sets):
            if j not in act: del sets[j]
        mean = new; A, B0 = set(geo(k).parts()), set(geo(k-1).parts())
        if A-B0: ev.append('birth%d' % len(A-B0))
        if B0-A: ev.append('death%d' % len(B0-A))
        out.append(dict(s=s, F=list(map(float, F)), P=float(F@V.ravel()), E=E, ev=ev, w=list(act.values()), sh=float(sh), joins=[sets[j]['why'].get('joins', 0) for j in act], V=V.ravel().tolist()))
        if keep and k in keep: keep[k] = (P, mean, sets)
        gs = {i: g for i, g in gs.items() if i >= k-1}
    return out
def kicks(out, skip=.15):
    """force along the motion; kick = |F_n - straight line through the two steps before| over the mean force"""
    f = np.array([o['P'] for o in out]); s = np.array([o['s'] for o in out]); m = abs(f[s > skip]).mean(); k = np.zeros(len(f)); k[2:] = abs(f[2:]-2*f[1:-1]+f[:-2])/m
    r = {}; near = {}
    for i in range(2, len(f)):
        if s[i] < skip: continue
        e = [x.rstrip('0123456789') for j in range(max(i-2, 0), i+1) for x in out[j]['ev']]
        t = 'birth' if 'birth' in e else 'death' if 'death' in e else 'set' if 'set' in e else 'quiet'
        if k[i] > r.get(t, (0, 0))[0]: r[t] = (float(k[i]), float(s[i]))
    return dict(mean=float(m), **r), k, f
if __name__ == '__main__':
    a = dict(x.split('=') for x in sys.argv[2:]); sc = a.pop('scene'); kw = {k: (v if k == 'mode' else int(v) if k in ('steps', 'nq') else float(v)) for k, v in a.items()}
    o = march(sc, **kw); r, k, f = kicks(o); r.update(a, scene=sc); print(json.dumps(r))
    i = np.argsort(-k)[:12]
    for j in (sorted(i) if 'v' in sys.argv[1] else ()): print('   s %.5f kick %.5f F %.3f' % (o[j]['s'], k[j], f[j]), o[j]['ev'], np.round(o[j]['w'], 4))
    json.dump(dict(r=r, F=[(x['s'], x['P'], x['E'], x['ev']) for x in o]), open(sys.argv[1], 'w'))
