"""attempts to break. python brk.py OUT KIND ARG"""
import sys, json, time, math, traceback, numpy as np, iface, mscene as ms, sc as S, tru, os, importlib
leanb = importlib.import_module(os.environ.get('LEAN', 'leanb'))
from iface import rect, wall, poly, scene
from atl import eig, vec, Bform, Zform, true_energy, past, rest, dense, bflow, ferr, L, put
kind, arg = sys.argv[2], sys.argv[3]; TH = .41; OFF = np.array([[.37, .21], [.81, .64], [.12, .93]])
def bent(rim, conv, x, g):
    """bent body from convex parts, lowest point at gap g"""
    rim = np.array(rim, float); y = g-rim[:, 1].min(); f = lambda p: (np.array(p, float)+[x, y]).tolist(); return dict(body=0, ref=[x, y], disc=None, rim=[f(rim)], conv=[f(p) for p in conv])
def notch(up): R = [[-1, -.5], [1, -.5], [1, .5], [.141, .5], [0, -.3], [-.141, .5], [-1, .5]]; C = [[[-1, -.5], [0, -.5], [0, -.3], [-.141, .5], [-1, .5]], [[0, -.5], [1, -.5], [1, .5], [.141, .5], [0, -.3]]]; z = 1 if up else -1; return [[z*a, z*b] for a, b in R], [[[z*a, z*b] for a, b in c] for c in C]
def star(n=5, r=.35, R=1.1): t = 2*np.pi*np.arange(2*n)/(2*n)-np.pi/2; P = np.stack([np.where(np.arange(2*n) % 2, r, R)*np.cos(t), np.where(np.arange(2*n) % 2, r, R)*np.sin(t)], 1); return P.tolist(), [P[1::2].tolist()]+[[P[2*k-1].tolist(), P[2*k].tolist(), P[(2*k+1) % (2*n)].tolist()] for k in range(n)]
def cross(t=.05, a=1.): b = t/2; return [[-b, -a], [b, -a], [b, -b], [a, -b], [a, b], [b, b], [b, a], [-b, a], [-b, b], [-a, b], [-a, -b], [-b, -b]], [[[-b, -a], [b, -a], [b, -b], [-b, -b]], [[b, -b], [a, -b], [a, b], [b, b]], [[-b, b], [b, b], [b, a], [-b, a]], [[-a, -b], [-b, -b], [-b, b], [-a, b]], [[-b, -b], [b, -b], [b, b], [-b, b]]]
tri = lambda deg, l=1.5: [[0, 0], [l*math.sin(math.radians(deg/2)), l*math.cos(math.radians(deg/2))], [-l*math.sin(math.radians(deg/2)), l*math.cos(math.radians(deg/2))]]
gon = lambda n, r=.7: S.ring((0, 0), r, n).tolist()
W = S.W0
def scn(nm):
    k, *z = nm.split('_'); z = [float(x) for x in z]; g = z[0] if z else 0; w = W(); at = lambda P, t=0.: [S.at(S.turn(P, t), 3.3, g)]
    if k == 'gon': B = at(gon(int(z[1])))
    if k == 'spike': B = at(tri(20))                                   # tip of 20 degrees at the floor
    if k == 'tip': B = at(tri(z[1]))
    if k == 'lying': B = at(tri(20), 1.35)                             # the same on its side
    if k == 'notchup': B = [bent(*notch(True), 3.3, g)]
    if k == 'notchdown': B = [bent(*notch(False), 3.3, g)]
    if k == 'star': B = [bent(*star(), 3.3, g)]
    if k == 'cross': B = [bent(*cross(), 3.3, g)]
    if k == 'crosst': r, c = cross(); B = [bent(S.turn(r, .5), [S.turn(p, .5) for p in c], 3.3, g)]
    if k == 'box': B = at(rect(-1, -.5, 1, .5))
    if k == 'chan': w = wall(rect(0, 0, 7.4, 1.2)); B = [S.at(rect(-.9, -.6+g, .9, .6-g), 3.3, g)]           # box between two walls
    if k == 'tips': w = wall(rect(0, 0, 7.4, 1.6)); B = [S.at([[-1, 0], [0, -.8+g], [1, 0], [0, .8-g]], 3.3, g)]    # rhombus, a tip at each wall
    if k == 'jam': w = wall(rect(0, 0, 7.4, 1.2)); B = [S.at(rect(-.9, -.6+g, .9, .6-g), .9+g, g)]           # box filling the end of a channel, three films
    if k == 'needle': B = at(rect(-.9, -.0025, .9, .0025), .5)
    if k == 'slivers': B = at([[-1, 0], [1, -.02], [1, .02]])           # triangle of 2 degrees
    if k == 'stick': B = [S.at(rect(-.05, -.5, .05, .5), 3.3, g), dict(S.at(rect(-.05, -.5, .05, .5), 3.3+.1+g, g), body=1)]     # two thin uprights, a slot between and films below
    return S.fix(iface.turned(scene(k, 't', w, B), TH, [3.3, 2.])), dict(kind=nm)
def job(nm, f):
    t = time.time()
    try: d = f()
    except Exception: d = dict(kind=nm, crash=traceback.format_exc()[-800:]); print(d['crash'])
    d.update(task=kind, sec=time.time()-t); put(d)
def X_(sc): room, B, ref = S.polys(sc); return S.pts(S.rng(5), room, B)
Q0 = np.array([[.8, -.6, .5]])
def one(nm, a, still=False, stop=False, **k):
    sc, inf = scn(nm); q = np.resize(Q0, (iface.nbody(sc), 3)); room, B, ref = S.polys(sc); from_ = __import__('atl').least(room, B); dt = min(1/64, .15*from_); w = None if still else past(sc, q, dt, a, z=1.2 if a > 1e5 else .8); return dense(sc, OFF[:2], dict(inf, dt=dt, still=still, stop=stop), X_(sc), a, 0*q if stop else q, w, **dict(k, **(dict(hs=(1.,), qs=(1.7, 1.2)) if a > 1e5 else {})))
if kind == 'rest':
    for nm in arg.split(','): sc, inf = scn(nm); job(nm, lambda: rest(sc, OFF[:2], inf, X_(sc), hs=(1.,), hid=(1.,), hz=((1., 1),)[:int(leanb.__name__ == 'leanb')], nt=600 if nm[:3] == 'gon' and nm[4:9] != '.0001' else None, qs=(3., 2.) if nm.split('_')[1] == '.0001' else (1., .6)))
if kind == 'step':
    a = float(sys.argv[4])
    for nm in arg.split(','): job(nm, lambda: one(nm, a, 'still' in sys.argv, 'stop' in sys.argv, hs=(1.,), hz=((1., 1),)[:int(leanb.__name__ == 'leanb')]))
if kind in ('knob', 'knobstep'):                                     # points, ridge, reach: the same scene
    a = float(sys.argv[4]) if kind == 'knobstep' else 0.
    for nm in arg.split(','):
        def f():
            sc, inf = scn(nm); room, B, ref = S.polys(sc); n = 3*len(B); d = dict(inf, a=a, r=[]); q = np.resize(Q0, (len(B), 3)).ravel(); w = past(sc, q, min(1/64, .15*__import__('atl').least(room, B)), a) if a else None; T = tru.T(room, B, ref, a, .6, w); size = max(np.hypot(*(B[0]-ref[0]).T)); Ft = T.F@np.r_[q, 1.]
            for h in (1., .5):
                for z in (dict(nq=6), dict(nq=8), dict(nq=10), dict(), dict(nq=16), dict(nq=20), dict(nq=24, small=.02, fac=1.4), dict(ridge=1e-15), dict(ridge=1e-11), dict(ridge=1e-9), dict(reach=3.), dict(reach=1.5), dict(nk=1), dict(nk=5), dict(nk=5, nq=20)):
                    if z.get('nq') == 24 and h < 1: continue
                    s, C, F, e = Bform([room]+B, ref, OFF[0]*h, h, a, w, np.eye(n), **z); e['e'] = eig(s.solve(np.eye(n))[1], T.R)
                    if a: e['f'] = vec(s.solve(q, 1.)[1][:, 0], Ft, size)
                    d['r'].append(dict(e, h=h, knob=z)); print(nm, h, z, e, flush=True)
            return d
        job(nm, f)
if kind == 'shift':                                                   # lattice moved by 1e-4 cell, a lattice line over a corner; and a wide sweep of 40 moves over a whole cell
    a = float(sys.argv[4])
    for nm in arg.split(','):
        def f():
            sc, inf = scn(nm); room, B, ref = S.polys(sc); q = np.resize(Q0, (len(B), 3)).ravel(); w = past(sc, q, min(1/64, .15*__import__('atl').least(room, B)), a) if a else None; T = tru.T(room, B, ref, a, .7, w); Ft = T.F@np.r_[q, 1.]; d = dict(inf, a=a, F=L(Ft))
            for h in (1., .5):
                for st, n in ((1e-4, 16), (.025, 40)): d['h%g_%g' % (h, st)] = [L(Bform([room]+B, ref, B[0][0]+h*st*(i-n/2+.5)*np.array([1., .7]), h, a, w, q)[2]) for i in range(n)]; G = np.array(d['h%g_%g' % (h, st)])[:, :2, 0]; print(nm, h, st, 'largest change a move %', 100*np.hypot(*np.diff(G, axis=0).T).max()/np.hypot(*Ft[:2]), 'span', 100*np.hypot(*np.ptp(G, 0))/np.hypot(*Ft[:2]), flush=True)
            return d
        job(nm, f)
if kind == 'list':                                                    # the list of lengths gains a member as density / step passes h^2-dependent values: same flow asked just before and just after
    for nm in arg.split(','):
        def f():
            sc, inf = scn(nm); room, B, ref = S.polys(sc); q = np.resize(Q0, (len(B), 3)).ravel(); d = dict(inf, r=[])
            for h in (1., .5):
                for a0 in (256/h**2, 1024/h**2, 16384/h**2):
                    w = past(sc, q, min(1/64, .15*__import__('atl').least(room, B)), a0); T = tru.T(room, B, ref, a0, .7, w); Ft = T.F@np.r_[q, 1.]; F = []; N = []
                    for z in (-1e-5, 1e-5): s, C, G, e = Bform([room]+B, ref, OFF[0]*h, h, a0*(1+z), w, q); F.append(G[:, 0]); N.append(len(s.Ls))
                    e = dict(h=h, a=a0, lengths=N, jump=100*float(np.hypot(*(F[1]-F[0])[:2])/np.hypot(*Ft[:2])), e=[vec(x, Ft, 1.) for x in F]); d['r'].append(e); print(nm, e, flush=True)
            return d
        job(nm, f)
if kind == 'tipknob':                                                 # what cures the sharp tip: points, reach, cells, shorter lengths, copies
    for nm in arg.split(','):
        def f():
            sc, inf = scn(nm); room, B, ref = S.polys(sc); T = tru.T(room, B, ref, 0., .6); d = dict(inf, r=[])
            for h, z in ((1., {}), (1., dict(nq=20)), (1., dict(reach=4.)), (1., dict(nk=5, nq=20)), (1., dict(Ls=[1/256, 1/64, 1/16, 1/4])), (1., dict(Ls=[1/4096, 1/1024, 1/256, 1/64, 1/16, 1/4])), (.5, {}), (.25, {}), (1., dict(Ls=[1/1024, 1/256, 1/64, 1/16, 1/4], nk=5, nq=18)), (.25, dict(Ls=[1/1024, 1/256, 1/64, 1/16]))):
                s, C, F, e = Bform([room]+B, ref, OFF[0]*h, h, 0., None, np.eye(3), **z); e.update(e=eig(F, T.R), diag=L(100*(np.diag(F)/np.diag(T.R)-1)), h=h, knob=z); d['r'].append(e); print(nm, h, z, e, flush=True)
            return d
        job(nm, f)
