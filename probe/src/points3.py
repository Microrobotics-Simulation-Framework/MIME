"""Calculation points in 3-D. (a) several bodies, all boxes along the room's axes: one grid of bricks, lines graded towards every face. (b) else: each body's own rest places, made wider by a thin shell, carry a graded grid;
the room keeps its lattice; shares of the two add up to one (r7gpt, r7sr3: seats/r7sr3/pub/lay.py), room bricks halved where a shell passes. Sizes: near a face the shorter of .1 cell and 2.5 times the shortest layer function; near a room wall the latter."""
import math, numpy as np
def step(e): e = np.clip(e, 0, 1); return e**3*(10-15*e+6*e*e)
def graded(marks, top, slope):
    L = sorted(marks.items()); out = [L[0][0]]
    for (a, _), (b, _) in zip(L[:-1], L[1:]):
        x = np.linspace(a, b, 2001); s = np.full_like(x, top)
        for p, v in L: s = np.minimum(s, v+slope*abs(x-p))
        c = np.r_[0, np.cumsum((1/s[1:]+1/s[:-1])/2*np.diff(x))]; n = max(1, math.ceil(c[-1]-.15)); out += np.interp(np.arange(1, n+1)/n*c[-1], c, x).tolist(); out[-1] = b
    return np.array(out)
def bricks(g): return [np.stack([v.ravel() for v in np.meshgrid(*q, indexing='ij')], -1) for q in ([v[:-1] for v in g], [np.diff(v) for v in g])]
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); x = (x+1)/2; w = w/2; return np.stack([v.ravel() for v in np.meshgrid(x, x, x, indexing='ij')], -1), np.einsum('i,j,k->ijk', w, w, w).ravel()
def edges_of(S, i, ax):                            # where a load on part of a body begins or ends
    o = set()
    for l in S.loads:
        for p in l.get('parts', []):
            if p['on'] == S.bodies[i].name and p.get('box'): o |= {round(float(v), 9) for v in (p['box'][0][ax], p['box'][1][ax]) if abs(abs(v)-S.bodies[i].half[ax]) > 1e-9 and abs(v) < S.bodies[i].half[ax]}
    return o
def split(sc, lo, dl, at):
    """pieces halved along their longer sides until none is longer than the smallest function living there; at(q): room place of piece places"""
    if not sc.live_at: return lo, dl
    C = np.stack([v.ravel() for v in np.meshgrid(*[np.linspace(.02, .98, 4)]*3, indexing='ij')], -1); out = []
    while len(lo):
        y = at((lo[:, None]+dl[:, None]*C).reshape(-1, 3)); need = np.full(len(y), 9.)
        for h, m in sc.live_at: i = np.clip((y/h).astype(int), 0, np.array(m.shape)-1); need[m[i[:, 0], i[:, 1], i[:, 2]]] = h
        need = need.reshape(len(lo), -1).min(1); m = dl.max(1); go = m > 1.01*sc.o['span']*need/sc.o['fine']; out.append((lo[~go], dl[~go])); lo, dl, m = lo[go], dl[go], m[go]
        if not len(lo): break
        half = dl > .55*m[:, None]; a, c = [], []
        for t in np.ndindex(2, 2, 2): t = np.array(t); k = ((t == 0) | half).all(1); a.append(lo[k]+dl[k]/2*t*half[k]); c.append(np.where(half[k], dl[k]/2, dl[k]))
        lo, dl = np.concatenate(a), np.concatenate(c)
    return tuple(np.concatenate(v) for v in zip(*out))
def points(sc):
    S, h, o = sc.S, sc.h, sc.o; n = int(o['ng']); lev = o['fine']; al = sc.al; f = o['face']*min(.1*h, 2.5*min(sc.Ls or [h]))/lev; top, slope = .55*h/lev, .9/lev; fw = 2.5*min(sc.Ls or [.5*h])/lev; X, W = gauss(n)
    if len(S.bodies) > 1 and not S.d.get('welds') and all(b.shape == 'box' and abs(abs(b.Q).max(1)-1).max() < 1e-9 for b in S.bodies): return level(sc, f, fw, top, slope, X, W)
    P, V, Lb, D = [], [], [], []; tie = {t: i for i, j in S.d.get('welds', []) for t in (i, j)}
    for i, b in enumerate(S.bodies):
        hf = b.half; far = min(gaps(S, i, [j for j in tie if i in tie and tie[j] == tie[i]])); D.append(min(.3*h, .45*far[1], .6*(b.Rad-hf[2]) if b.Rad else 9.) if b.shape != 'ball' else .3*h); d = D[i]
        if i in tie:
            if i != tie[i]: continue
            c = S.bodies[next(j for j in tie if tie[j] == i and j != i)]; k = S.bodies.index(c); r = b.Q.T@(c.c-b.c); g = []      # one grid for both, in the first one's own places
            for a in range(3):
                z = [(-hf[a], f), (hf[a], f), (r[a]-c.half[a], f), (r[a]+c.half[a], f)]+[(r[a]+v, .15*h/lev) for v in edges_of(S, k, a)]; m = {min(v for v, _ in z)-d: d/2/lev, max(v for v, _ in z)+d: d/2/lev}
                for v, u in z:
                    if all(abs(v-q) > 1e-7 for q in m): m[v] = u
                g.append(graded(m, top, slope))
            lo, dl = split(sc, *bricks(g), b.fwd); mid = lo+dl/2; q1 = (abs(mid) < hf).all(1); lo, dl, mid = lo[~q1], dl[~q1], mid[~q1]; in2 = (abs(mid-r) < c.half).all(1); q = lo[:, None]+dl[:, None]*X; y = b.fwd(q).reshape(-1, 3); t = 1-(1-share(b, y, d, S.room, h))*(1-share(c, y, min(.3*h, d), S.room, h)); w = W*dl.prod(1)[:, None]*np.where(in2[:, None], 1., t.reshape(q.shape[:2])); P.append(y); V.append(w.ravel()); Lb.append(np.repeat(np.where(in2, k, -1), len(W))); continue
        if b.shape == 'ball': y, w = shell(b, h, f, top, slope, X, W, S.room, lev, sc.live_at); inner = np.zeros(len(y), bool); q = None
        else:
            g = []
            for a in range(3):
                m = {-hf[a]-d: d/2/lev, -hf[a]: min(f, .4*far[0]/lev), hf[a]: min(f, .4*far[0]/lev), hf[a]+d: d/2/lev}
                for v in edges_of(S, i, a): m[v] = .15*h/lev
                if o['line'] and abs(abs(b.Q).max(1)-1).max() < 1e-9:
                    r = int(abs(b.Q[:, a]).argmax()); L = (np.arange(1, round(S.room[r]/h*o['line']))*h/o['line']-b.c[r])*b.Q[r, a]
                    for v in L:
                        if min(m) < v < max(m) and min(abs(v-q) for q in m) > .02*h: m[float(v)] = 9.
                g.append(graded(m, top, slope))
            lo, dl = split(sc, *bricks(g), b.fwd); inner = (abs(lo+dl/2) < hf).all(1)
            if b.rigid: lo, dl, inner = lo[~inner], dl[~inner], inner[~inner]
            q = lo[:, None]+dl[:, None]*X; det = (b.Rad-q[..., 2])/b.Rad if b.Rad else 1.; y = b.fwd(q); w = W*dl.prod(1)[:, None]*det*np.where(inner[:, None], 1., share(b, y.reshape(-1, 3), d, S.room, h).reshape(y.shape[:2]))
        P.append(y.reshape(-1, 3)); V.append(w.ravel()); Lb.append(np.repeat(np.where(inner, i, -1), len(W)))
    g = [graded({0.: fw, **{k*h: 9. for k in range(1, round(S.room[a]/h))}, float(S.room[a]): fw}, top, slope) for a in range(3)]; lo, dl = split(sc, *bricks(g), lambda y: y); C = np.stack([v.ravel() for v in np.meshgrid(*[np.linspace(0, 1, 4)]*3, indexing='ij')], -1); done = []
    while len(lo):
        p = (lo[:, None]+dl[:, None]*C).reshape(-1, 3); m = dl.max(1); go = np.zeros(len(lo), bool); drop = go.copy()
        for i, b in enumerate(S.bodies): e, d = depth(b, p, D[i], S.room, h); e = e.reshape(len(lo), -1); d = d.reshape(len(lo), -1).min(1); drop |= e.max(1)+m/3 < 0; go |= (e.min(1)-m/3 < d) & (m > d/lev+1e-9)
        go &= ~drop; done.append((lo[~go & ~drop], dl[~go & ~drop])); lo, dl, m = lo[go], dl[go], m[go]
        if not len(lo): break
        half = dl > .55*m[:, None]; a, c = [], []
        for t in np.ndindex(2, 2, 2): t = np.array(t); k = ((t == 0) | half).all(1); a.append(lo[k]+dl[k]/2*t*half[k]); c.append(np.where(half[k], dl[k]/2, dl[k]))
        lo, dl = np.concatenate(a), np.concatenate(c)
    lo, dl = (np.concatenate(v) for v in zip(*done)); y = (lo[:, None]+dl[:, None]*X).reshape(-1, 3); w = (W*dl.prod(1)[:, None]).ravel()
    for i, b in enumerate(S.bodies): w = w*(1-share(b, y, D[i], S.room, h))
    P.append(y); V.append(w); Lb.append(np.full(len(y), -1)); rep = dict(D=[round(float(v), 4) for v in D], parts=[len(p) for p in P]); P, V, Lb = np.concatenate(P), np.concatenate(V), np.concatenate(Lb); k = V > 1e-13*V.max(); return P[k], V[k], Lb[k], rep
def chi(q, hf, d): return np.prod(1-step(np.maximum(abs(q)-hf, 0)/d), -1)
def thick(b, u, room, h):                          # shell of a ball in direction u: thinner where a wall is near, smooth
    s = np.zeros(len(u))+(.3*h)**-4.
    for a in range(3):
        for sg, g in ((-1, b.c[a]), (1, room[a]-b.c[a])): z = np.maximum(sg*u[:, a], .2); s = s+(.8*(g/z-b.R))**-4.
    return s**-.25
def slim(y, d, room): z = np.maximum(np.minimum(y, room-y), 1e-9); return (d**-4.+((1.5*z)**-4.).sum(1))**-.25      # shell of a box or sheet: thinner where a wall is near
def share(b, y, d, room, h):
    if b.shape != 'ball': return chi(b.inv(y), b.half, slim(y, d, room)[:, None])
    r = y-b.c; p = np.linalg.norm(r, axis=1); o = np.ones(len(y)); k = p > b.R; o[k] = 1-step((p[k]-b.R)/thick(b, r[k]/p[k, None], room, h)); return o
def depth(b, y, d, room, h):                       # how far outside the body, and the shell there
    if b.shape != 'ball': return (abs(b.inv(y))-b.half).max(1), slim(y, d, room)
    r = y-b.c; p = np.maximum(np.linalg.norm(r, axis=1), 1e-9); return p-b.R, thick(b, r/p[:, None], room, h)
def shell(b, h, f, top, slope, X, W, room, lev, live):
    """six patches round a ball, pieces halved where the shell is thin"""
    P, V = [], []; m = max(3, math.ceil(b.R*1.6/top)); g = np.linspace(-1, 1, m+1)
    for a in range(3):
        for sg in (-1, 1):
            lo, dl = bricks([g, g])
            while True:
                t = lo+dl/2; u = dirs(a, sg, t); d = thick(b, u, room, h); need = np.minimum(top, 1.8*np.sqrt(b.R*d))
                for z in np.ndindex(4, 4):
                    y = b.c+b.R*dirs(a, sg, lo+dl*(np.array(z)/3))
                    for hl, m in live: i = np.clip((y/hl).astype(int), 0, np.array(m.shape)-1); k = m[i[:, 0], i[:, 1], i[:, 2]]; need[k] = np.minimum(need[k], hl)
                go = dl[:, 0]*b.R*.8 > need/lev
                if not go.any(): break
                l, e = lo[go], dl[go]/2; lo = np.concatenate([lo[~go]]+[l+e*np.array(t) for t in np.ndindex(2, 2)]); dl = np.concatenate([dl[~go]]+[e]*4)
            for k in range(len(lo)):
                e = graded({0.: f/float(d[k]), 1.: .5/lev}, 1., slope); r0, dr = e[:-1], np.diff(e); t = lo[k]+dl[k]*X[:, 1:]; u, J = dirs(a, sg, t, True); D = thick(b, u, room, h)
                for p, q in zip(r0, dr): z = p+q*X[:, 0]; r = b.R+D*z; P.append(b.c+r[:, None]*u); V.append(W*q*D*dl[k].prod()*r*r*J*(1-step(z)))
    return np.array(P), np.array(V)
def dirs(a, sg, t, jac=False):                     # equal-angle cube patch
    p = np.tan(np.pi/4*t); v = np.zeros((len(t), 3)); v[:, a] = sg; v[:, (a+1) % 3] = p[:, 0]; v[:, (a+2) % 3] = p[:, 1]; r = np.linalg.norm(v, axis=1); u = v/r[:, None]
    return (u, (np.pi/4)**2*(1+p[:, 0]**2)*(1+p[:, 1]**2)/r**3) if jac else u
def skin(b, m=25):
    if b.shape == 'ball': g = np.linspace(-1, 1, 13); T = np.stack([v.ravel() for v in np.meshgrid(g, g)], 1); return np.concatenate([b.c+b.R*dirs(a, s, T) for a in range(3) for s in (-1, 1)])
    g = np.linspace(-1, 1, m); T = np.stack([v.ravel() for v in np.meshgrid(g, g)], 1); o = []
    for a in range(3):
        for s in (-1, 1): q = np.zeros((len(T), 3)); q[:, a] = s; q[:, (a+1) % 3] = T[:, 0]; q[:, (a+2) % 3] = T[:, 1]; o.append(b.fwd(q*b.half))
    return np.concatenate(o)
def gaps(S, i, skip=()):
    y = skin(S.bodies[i]); w = min(y.min(), (S.room-y).min()); o = 9.
    for j, b in enumerate(S.bodies):
        if j != i and j not in skip: e = depth(b, y, 1., S.room, 1.)[0]; o = min(o, float(e.min()), float(depth(S.bodies[i], skin(b), 1., S.room, 1.)[0].min()))
    return [(float(w), o)]
def level(sc, f, fw, top, slope, X, W):
    S = sc.S; g = []
    for a in range(3):
        m = {0.: fw, float(S.room[a]): fw}
        for i, b in enumerate(S.bodies):
            k = int(abs(b.Q[a]).argmax()); c, e = b.c[a], b.half[k]; ed = [(b.Q[a, k]*v+c, .15*sc.h) for v in edges_of(S, i, k)]
            for v, z in [(c-e, f), (c+e, f)]+ed: m[round(float(v), 12)] = min(z, m.get(round(float(v), 12), 9.))
        if sc.o['knots']:                          # pieces end at the room's own spline lines too, as in (b)
            for k in range(1, round(S.room[a]/sc.h)):
                if min(abs(k*sc.h-v) for v in m) > .1*sc.h: m[k*sc.h] = 9.
        g.append(graded(m, top, slope))
    lo, dl = split(sc, *bricks(g), lambda y: y); mid = lo+dl/2; lab = S.where(mid); k = np.array([l < 0 or not S.bodies[l].rigid for l in lab]); lo, dl, lab = lo[k], dl[k], lab[k]; return (lo[:, None]+dl[:, None]*X).reshape(-1, 3), (W*dl.prod(1)[:, None]).ravel(), np.repeat(lab, len(W)), dict(grid=[len(v)-1 for v in g])
