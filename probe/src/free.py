"""bodies pushed by given forces through dense fluid; each code carries its own flow and its own places. python free.py OUT FORM SCENE H key=value ..   FORM T mesh, B, D, Z
time unit = one step; viscosity 1; fluid density = a; body density = 2 a. Place first with the old speed, then speed and flow together (backward Euler)."""
import os, importlib, sys, json, time, math, numpy as np, iface, sc as S, tru, atl, leanb, zpot, zpot_space as zs, mscene as ms
from iface import rect, scene
leand = importlib.import_module(os.environ.get('DD', 'leand')); TH = .41; NR, TX = np.array([-np.sin(TH), np.cos(TH)]), np.array([np.cos(TH), np.sin(TH)]); OFF = np.array([[.37, .21], [.81, .64]])
def sceneof(k):
    """-> scene, loads (steps, bodies, 3: into the wall, along it, torque), told speeds for the first steps or None"""
    a = 300.; box = lambda g, t=0.: S.at(S.turn(rect(-1, -.5, 1, .5), t), 3.3, g); L = []; told = None
    if k in ('steady', 'steady3k'): B = [box(.04)]; L = [(1000, 0, 0)]*60+[(0, 30, 0)]*15+[(0, 0, 0)]*10; a = 300. if k == 'steady' else 3000.
    if k in ('strong', 'strong3k'): B = [box(.04)]; L = [(2/(.04*.75**n)**2, 0, 0) for n in range(12)]+[(0, 30, 0)]*10+[(0, 0, 0)]*8; a = 300. if k == 'strong' else 3000.
    if k == 'slam': B = [box(.04)]; L = [(8/(.04*.5**n)**2, 0, 0) for n in range(5)]+[(0, 3, 0)]*10+[(0, 0, 0)]*5      # each step halves the gap
    if k == 'slamt': B = [box(.06, .02)]; L = [(x, 0, 0) for x in (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000)]+[(0, 3, 0)]*10+[(0, 0, 0)]*5
    if k == 'disclow': B = [S.at(S.ring((0, 0), .7, 96), 3.3, .01)]; L = [(30, 0, 0)]*20+[(0, 3, 0)]*6+[(0, 0, 0)]*4
    if k == 'weak': B = [box(.04)]; L = [(2/(.04*.75**n)**2, 0, 0) for n in range(12)]+[(0, .1, 0)]*10                    # a very small pull after a strong push
    if k == 'pump': B = [box(.04)]; L = [(8000*math.sin(2*math.pi*(n+.5)/24), 30*math.cos(2*math.pi*(n+.5)/24), 0) for n in range(96)]
    if k == 'release': B = [box(.04)]; L = [(2/(.04*.75**n)**2, 0, 0) for n in range(12)]+[(0, 0, 0)]*12
    if k == 'swing': B = [box(.04)]; L = [(1000*math.sin(2*math.pi*(n+.5)/24), 30*math.cos(2*math.pi*(n+.5)/24), 0) for n in range(72)]
    if k == 'disc': B = [S.at(S.ring((0, 0), .7, 96), 3.3, .1)]; L = [(4, 0, 0)]*20+[(12, 0, 0)]*18+[(0, 3, 0)]*15+[(0, 0, 0)]*10
    if k == 'tilt': B = [box(.05, .12)]; L = [(150, 0, 0)]*50+[(0, 20, 0)]*15+[(0, 0, 0)]*10
    if k == 'stack':
        b1 = S.at(rect(-1, -.2, 1, .2), 3.3, .04); b2 = dict(S.at(S.ring((0, 0), .6, 96), 3.4, .5), body=1); B = [b1, b2]; L = [[(0, 0, 0), (10, 0, 0)]]*50+[[(0, 0, 0), (0, 5, 0)]]*20
    if k[:4] == 'told': g1 = float(k[4:]); B = [box(2*g1)]; told = 5; L = [(0, 0, 0)]*17; vt = g1/5; a = 300.               # control: pressed at a told speed, then let go
    s = S.fix(iface.turned(scene(k, 't', S.W0(), B), TH, [3.3, 2.])); L = np.array(L, float).reshape(len(L), len(B), 3); return s, L, a, (told, vt) if told else None
def step(kind, h, sc, a, w, off, A, kw):
    """-> matrix, force of the old flow, flow(q), old flow's energy, count"""
    room, B, ref = S.polys(sc); n = 3*len(B)
    if kind == 'T': s = tru.T(room, B, ref, a, h, w); return s.F[:, :n], s.F[:, n], s.flow, s.c0, s.tri
    if kind in 'BD':
        lean = leanb if kind == 'B' else leand; s = lean.Space([room]+B, ref, off*h, h, a, w=w, **kw, **({} if a else dict(Ls=lean.lengths(h, A)))); C, f = s.solve(np.hstack([np.eye(n), np.zeros((n, 1))]), np.r_[np.zeros(n), 1.] if a else 0.)
        return f[:, :n], f[:, n], lambda q: lean.old(s, C@np.r_[q, 1.], np.reshape(q, (-1, 3))), s.c0, s.nnz
    G, fd, d = atl.Zform(sc, h, off*h, a, w, field=True)
    def flow(q):
        q1 = np.r_[q, 1.] if w else np.array(q); fo = zpot.Field(fd[0], fd[1], fd[2]@q1[:, None], np.reshape(q, (-1, 1))); q3 = np.reshape(q, (-1, 3))
        def v(X):
            o = np.zeros((len(X), 2)); t = ms.inpoly(X, room)
            for b in range(len(B)): i = ms.inpoly(X, B[b]); y = X[i]-ref[b]; o[i] = np.stack([q3[b, 0]-q3[b, 2]*y[:, 1], q3[b, 1]+q3[b, 2]*y[:, 0]], 1); t &= ~i
            j = np.flatnonzero(t & zpot.kn.where(X, fo.sp.G.seg, fo.sp.G.circ)); o[j] = fo(X[j])[0, :2].T; return o
        return v
    return G[:n, :n], (G[:n, n] if w else np.zeros(n)), flow, 0., d['nnz']
def run(kind, k, h, lat=0, kw={}, every=5, out=None):
    base, L, a, told = sceneof(k); nb = L.shape[1]; n = 3*nb; room, B, ref = S.polys(base); ar = [ms.area(b) for b in B]; M = []
    for s, b, A in zip(base['solids'], B, ar): r = np.roll(b, -1, 0)-ref[0]*0; c = ms.cen(b); u, v = b-c, np.roll(b, -1, 0)-c; cr = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]; J = float((cr*((u*u).sum(1)+(u*v).sum(1)+(v*v).sum(1))).sum()/12); M += [2*a*A, 2*a*A, 2*a*J]
    M = np.array(M); off = OFF[lat]; P = np.zeros((nb, 3)); q = np.zeros(n); r = S.rng(3); XX = r.uniform(room.min(0), room.max(0), (900, 2)); XX = XX[ms.inpoly(XX, room) & (np.min([ms.segd(XX, b) for b in B], 0) > .5) & ~np.any([ms.inpoly(XX, b) for b in B], 0)]; t0 = time.time(); o = dict(form=kind, scene=k, h=h, lat=lat, kw=kw, a=a, P=[], q=[], gap=[], load=[], Eb=[], Ew=[], Ef=[], work=[], room={}, F=[], own=[])
    w = None; loc = lambda v: np.reshape(v, (-1, 3))
    for i in range(0, len(L)+1):
        if i: P = P+loc(q)
        sc = scene('t', 't', base['wall'], iface.placed(base, P)); room, B, ref = S.polys(sc)
        if any(not ms.inpoly(b, room).all() for b in B): o['hit'] = i; print('HIT', i); break
        g = atl.least(room, B); R, f0, flow, c0, cnt = step(kind, h, sc, a if i else 0., w, off, a, kw); ld = np.zeros(n)
        if i: l = L[i-1]; ld = np.concatenate([np.r_[-z[0]*NR+z[1]*TX, z[2]] for z in l])
        if told and i <= told[0]: qn = np.r_[-NR*told[1], 0.]
        elif i == 0: qn = np.zeros(n)
        else: qn = np.linalg.solve(np.diag(M)+R, ld+M*q-f0)
        w = flow(qn); F = R@qn+f0
        if i:
            for z, v in zip(('P', 'q', 'gap', 'load', 'Eb', 'Ew', 'work', 'F', 'own'), (P.tolist(), qn.tolist(), g, ld.tolist(), .5*float(M@qn**2), c0, float(ld@qn), F.tolist(), f0.tolist())): o[z].append(v)
            if i % every == 0 or i == len(L) or i in (12, 60): o['room'][i] = w(XX).tolist()
            print(kind, k, i, 'gap %.5f' % g, 'q %.3e %.3e %.3e' % (qn[:2]@NR, qn[:2]@TX, qn[2]), round(time.time()-t0), flush=True)
        q = qn
    o.update(count=cnt, sec=time.time()-t0)
    if out: open(out, 'a').write(json.dumps(o)+'\n')
    return o
if __name__ == '__main__':
    kw = dict(z.split('=') for z in sys.argv[5:]); lat = int(kw.pop('lat', 0)); kw = {z: float(v) if z in ('reach', 'ridge') else int(v) for z, v in kw.items()}
    for k in sys.argv[3].split(','): run(sys.argv[2], k, float(sys.argv[4]), lat, kw, out=sys.argv[1])
