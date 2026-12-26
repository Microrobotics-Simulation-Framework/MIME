"""fourteen drawn scenes of a disc that loses volume, and one time driver shared by three codes.
python drv.py code scene steps mesh -> <code>_<scene>_<steps>_<mesh>.jsonl"""
import json, math, sys, time
import numpy as np
C_, S_ = math.cos(.3), math.sin(.3); CEN = np.array([3.3, 2.7]); L, H = 5., 4.; LAW = 300.
def back(s, t): return CEN+np.array([C_*(s-L/2)-S_*(t-H/2), S_*(s-L/2)+C_*(t-H/2)])
BOX = [(0, 0), (L, 0), (L, H), (0, H)]; BX, BY = 2.6, 1.9                 # the corner that sticks into the room
class Scene:
    """disc 0 shrinks; disc 1 (if any) takes its volume, else the right side is open; pil: a disc that stands still"""
    def __init__(s, name):
        s.name = name; k = int(name[1:].split('m')[0].split('d')[0]); r = np.random.default_rng([7319, k]); u = lambda a, b: float(a+(b-a)*r.random()); lg = lambda a, b: float(a*(b/a)**r.random()); s.kind = 'x'; s.free = False; s.old = name[0] == 'c'; room = [back(*q) for q in BOX]; s.blocks = []; s.ends = []; hull = room; d = []; big = (3.6, 2.2, .6)
        if name[0] == 'c':                                               # a scene run by others before, in their room, to compare three programs
            f = lambda a, b: np.array([4.6, 3.4])+np.array([C_*(a-3.6)-S_*(b-2.5), S_*(a-3.6)+C_*(b-2.5)]); room = hull = [f(*q) for q in ((0, 0), (7.2, 0), (7.2, 5), (0, 5))]; d = [(*f(2.1, .35+.05), .35), (*f(4.9, 2.7), .8)]; s.free = True; s.loss = .31; s.off = (.13, .27)
        else:
            R = lg(.1, .5); g = lg(.01, .5); s.loss = u(.31, .4); s.off = (u(.1, .9), u(.1, .9)); at = u(1.3, 2.2)
            if k in (1, 2): R = [.12, .35][k-1]*u(.85, 1.15); s.kind = 'o'; s.ends = [(*back(L, 0), *back(L, H))]; s.free = k == 2; g = [lg(.01, .03), lg(.03, .1)][k-1]; p = [(at, R+g, R)]
            elif k in (3, 4, 5): g = [lg(.01, .02), lg(.03, .1), lg(.2, .5)][k-3]; g2 = [lg(.01, .02), lg(.1, .5), lg(.01, .03)][k-3]; R = [.15, .1, .4][k-3]*u(.9, 1.1); p = [(R+g, R+g2, R), big]; s.free = False
            elif k in (6, 7): R = [.15, .3][k-6]*u(.9, 1.1); R2 = [.4, .5][k-6]; g = [lg(.01, .02), lg(.03, .1)][k-6]; y = [1.9, R+.05][k-6]; dy = [.3, R2-R][k-6]; p = [(1.5, y, R), (1.5+math.sqrt((R+R2+g)**2-dy*dy), y+dy, R2)]
            elif k in (15, 16, 17, 18): s.off = (.2, .17); s.loss = .385; R, g, g2 = [(.0912, .0445, 1.6), (.0912, .0445, .08), (.06, .03, .03), (.15, .3, .3)][k-15]; p = [(R+g, R+g2, R), big]      # the small disc of s4: far from the corner, deep in it, smaller, larger
            elif k in (8, 9): R = [.12, .35][k-8]*u(.9, 1.1); g = [lg(.01, .03), lg(.03, .1)][k-8]; Q = [1.0, .45][k-8]; a = u(-.3, .5); p = [(1.5+(Q+R+g)*math.cos(a), 1.7+(Q+R+g)*math.sin(a), R), (4.0, 3.1, .55), (1.5, 1.7, Q)]
            elif k == 10:                                                # round room of 24 sides
                hull = room = [CEN+2.*np.array([math.cos(t), math.sin(t)]) for t in 2*math.pi*np.arange(24)/24]; R = .2*u(.9, 1.1); g = lg(.01, .03); a = 2*math.pi*(18+u(0, 1))/24; m = 2*math.pi*(18.5)/24; rr = (2*math.cos(math.pi/24)-R-g)/math.cos(a-m); d = [(*(CEN+rr*np.array([math.cos(a), math.sin(a)])), R), (*(CEN+[.2, .5]), .6)]
            else:                                                        # room with a corner that sticks in: disc over the step (11) or beside its flank (12)
                room = [back(*q) for q in ((0, 0), (BX, 0), (BX, BY), (L, BY), (L, H), (0, H))]; s.blocks = [[back(*q).tolist() for q in ((BX, -1), (L+1, -1), (L+1, BY), (BX, BY))]]; e = k in (11, 14); R = (.15 if e else .3)*u(.9, 1.1); g = lg(.01, .03) if e else lg(.03, .1)      # 11, 12: a side's line, drawn on, parts the two discs; 13, 14: it does not
                p = [(BX+.4, BY+R+g, R) if e else (BX-R-g, BY-.5, R), {11: (1.2, 2.6, .55), 12: (1.3, 2.9, .5), 13: (1., .9, .5), 14: (4., 3.1, .5)}[k]]
            if not d: d = [(*back(a, b), q) for a, b, q in p]
        s.room = np.array(room); s.hull = np.array(hull); s.c = np.array([q[:2] for q in d], float); s.R = np.array([q[2] for q in d], float); s.nb = len(d); s.sgn = np.array([1., -1., 0.][:s.nb]); s.tgt = 1 if s.kind == 'x' else None; s.pil = [2] if s.nb > 2 else []; s.m = 3*s.nb+1; s.q0 = -s.loss*math.pi*s.R[0]**2
        e = np.array([back(L+1.5, H/2)]); s.o = lambda c: c[1] if s.tgt else e[0]
        P = s.room; s.sides = [(a, np.array([-(b-a)[1], (b-a)[0]])/np.hypot(*(b-a))) for a, b in zip(P, np.roll(P, -1, 0)) if not any(np.hypot(*(a-z[:2]))+np.hypot(*(b-z[2:])) < 1e-9 for z in s.ends)]
        r = np.random.default_rng([99, k]); X = P.min(0)+(P.max(0)-P.min(0))*r.random((400, 2)); s.pr = X[s.dist(X, s.c, s.R) > .03][:40]
    def dist(s, X, c, R):
        """distance to the nearest outline, less than nothing outside the fluid"""
        P = s.room; Q = np.roll(P, -1, 0); d = np.full(len(X), 1e9); ins = np.zeros(len(X), bool)
        for a, b in zip(P, Q):
            t = b-a; z = np.clip((X-a)@t/(t@t), 0, 1); d = np.minimum(d, np.hypot(*(X-a-z[:, None]*t).T)); f = (a[1] > X[:, 1]) != (b[1] > X[:, 1])
            if abs(t[1]) > 1e-14: ins ^= f & (X[:, 0] < a[0]+t[0]*(X[:, 1]-a[1])/t[1])
        d = np.where(ins, d, -d)
        for k in range(len(R)): d = np.minimum(d, np.hypot(*(X-c[k]).T)-R[k])
        return d
    def scene(s, c, R): return dict(name='s', group='s', rho=1., wall=dict(hull=s.hull.tolist(), blocks=s.blocks, rooms=[s.room.tolist()], ends=[list(map(float, e)) for e in s.ends]), solids=[dict(body=k, ref=c[k].tolist(), disc=[*c[k].tolist(), float(R[k])], rim=[], conv=[]) for k in range(s.nb)], paths=[dict(v=[0]*3, a=[0]*3, om=0., ph=0.)]*s.nb, probe=[], travel=1.)
RING = np.array([[math.cos(t), math.sin(t)] for t in np.arange(12)*math.pi/6])
def run(cs, mk, h, steps, out, stop=None):
    dt = 1./steps; c = cs.c.copy(); A = math.pi*cs.R**2; prev = None; un = ([0, 1, 2]+([3, 4, 5] if cs.tgt else []) if cs.free else [])+[3*cs.nb]; t0 = time.time(); live = [k for k in range(cs.nb) if cs.sgn[k]]
    for n in range((steps if stop is None else stop)+1):
        R = np.sqrt(A/math.pi); s = mk(cs, c, R, h, cs.off, steps if n else 0., dt, prev); K = sum(LAW/A[k] for k in live)
        M = s.G[np.ix_(un, un)].copy(); b = -s.g0[un]; M[-1, -1] += K; b[-1] += K*cs.q0; q = np.zeros(cs.m); q[un] = np.linalg.solve(M, b); s.finish(q); F = s.G@q+s.g0
        X = np.vstack([cs.pr, c[0]+RING*R[0]*1.15]); d = cs.dist(X, c, R); w = np.asarray(s.vel(X)); w = np.where((d > 0)[:, None], w, 0.)
        out.write(json.dumps(dict(n=n, A=A.tolist(), c=c.ravel().tolist(), q=q.tolist(), F=F.tolist(), G=float(s.G[-1, -1]), u=np.nan_to_num(w, nan=1e9).ravel().tolist(), warn=bool(s.warn), marks=s.marks, nun=int(s.nun)))+'\n'); out.flush()
        prev = s; c = c+dt*q[:3*cs.nb].reshape(-1, 3)[:, :2]; A = A+dt*q[-1]*cs.sgn
        if n in (0, 1, 2, 5) or n % 50 == 0: print(cs.name, n, round(time.time()-t0, 1), 's', flush=True)
if __name__ == '__main__':
    f, name, n, h = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); stop = int(sys.argv[5]) if len(sys.argv) > 5 else None; cs = Scene(name)
    if f == 'T': import tru as m
    elif f == 'P': import cp as m
    else: import cz as m, swx; m.swell = swx.swell; swx.IMAGE = f == 'I'; m.IMAGE = m.DISC = f == 'I'
    with open('_'.join(sys.argv[1:5])+'.jsonl', 'w') as o: run(cs, m.Step, h, n, o, stop)
