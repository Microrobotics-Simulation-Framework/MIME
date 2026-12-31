"""scene9.py: the scenes of round 9 (plane). Units: cell 1, viscosity 1, room 8 x 6 at rest, water of a given density.
One-step scenes:  S = one('sweep-box-x', q, 'FLAGSHIP')  -> a round 8 Scene (IFACE.md of round 8): S.bodies, S.where, S.mu, S.rho, S.force, S.names. q = place along the test's path.
                  dt=.025 halves the step. old=True (sweep-*-x, -y, -t only): the load `old` = the flow the matter brings, moved with the body; S.hold says at which speed the body is held.
Marches:          m = march('glide-box', 'HARD')  -> dict(room, rho = density, bodies=[dict(rest, kind, ...)], T, pose(t) -> (x, y, turn), rate(t)); told bodies only move as told; 'soft' has stiffness G, rest shape `rest`, start map F0 about the centre c, at rest at t = 0.
PLACES[test] = the places q to run (coarse: every fourth of the sweeps)."""
import os, json, math, numpy as np
import scene8
from scene8 import Scene, Pose
HERE = os.path.dirname(os.path.abspath(__file__)); PI = math.pi; ROOM = (8., 6.); C0 = np.array([4.15, 3.05]); R = .8; BOX = (2., 1.6)
POINT = dict(REST=0., FLAGSHIP=100., HARD=1000.); DT = .05                      # density; a = density / step = 0, 2,000, 20,000
def box(A=BOX[0], H=BOX[1]): return np.array([[-A/2, -H/2], [A/2, -H/2], [A/2, H/2], [-A/2, H/2]])
def disc(n=160, fine=None):                       # fine = (middle angle, half width, step): a stretch of outline with short sides, for thin gaps
    if fine is None: t = 2*PI*np.arange(n)/n
    else: m, w, d = fine; k = int(round(2*w/d)); a = m-w+2*w*np.arange(k+1)/k; j = int(round((2*PI-2*w)/(2*PI/n))); t = np.r_[a, m+w+(2*PI-2*w)*np.arange(1, j)/j]
    return R*np.c_[np.cos(t), np.sin(t)]
def body(rest, c, th=0.): p = dict(type='rigid', c=[float(v) for v in c], th=float(th)); return dict(outline=Pose(p).fwd(rest)[0].tolist(), rest=np.asarray(rest).tolist(), pose=p, stiff='rigid', rho=0., K=None)
def loads(B):                                      # push x, push y, turn on every body, each of total size 1 (0x, 0y, 0t, 1x, ...)
    L = []
    for i, b in enumerate(B):
        A, c, J = scene8.area(b['outline']); a = '(1/%.17g)' % A
        for n, f in (('x', [a, '0']), ('y', ['0', a]), ('t', ['-(y-%.17g)*%s' % (c[1], a), '(x-%.17g)*%s' % (c[0], a)])): L.append(dict(name='%d%s' % (i, n), parts=[dict(body=i, f=f)]))
    return L
class Shift:                                       # an old flow moved with the body by d: rigidly within 1.3 of its middle, fading to nothing at the walls; the map keeps it without divergence and along the walls
    def __init__(s, f, d): s.f, s.d = f, np.asarray(d, float)
    def __call__(s, x):
        x = np.atleast_2d(x); y, g = x.copy(), np.ones_like(x)
        for i in (0, 1):
            c = C0[i]+s.d[i]; r = x[:, i]-c; w = np.where(r > 0, ROOM[i]-c, c)-1.3; z = np.clip((abs(r)-1.3)/w, 0, 1); f = 1-z**3*(10-15*z+6*z*z); y[:, i] -= s.d[i]*f; g[:, i] = 1+s.d[i]*30*z**2*(1-z)**2/w*np.sign(r)      # g = d(old place)/d(new place)
        u = s.f(np.clip(y, 1e-9, np.array(ROOM)-1e-9)); return np.stack([u[:, 0]*g[:, 1], u[:, 1]*g[:, 0]], 1)
PAIR_N = np.array([-1., 1.])/2**.5; PAIR_T = np.array([1., 1.])/2**.5; GAP = .001*R; HOLE = .01*R
_s = np.array([.01, .02, .05, .1, .2, .4]); SMALL = np.r_[-_s[::-1], 0, _s]
FIN = np.linspace(-.8, .8, 17)
def _bodies(test, q):
    t = test.split('-')
    if t[0] == 'sweep':
        P = disc() if t[1] == 'disc' else box(); way = t[2]; th = .3 if way == 't' else 0.
        if way == 'floor': return [body(P, (3.65+q, .02+.8))]
        if way == 'turn': return [body(P, C0, q)]
        return [body(P, C0+((-.5+q, 0) if way in 'xt' else (0, -.5+q)), th)]
    if t[0] == 'pair': n = math.atan2(PAIR_N[1], PAIR_N[0]); a = C0-PAIR_N*(R+GAP/2)*.75; return [body(disc(fine=(n, .3, .002)), a), body(disc(fine=(n+PI, .3, .002)), a+PAIR_N*(2*R+GAP)+PAIR_T*q)]
    if t[0] == 'corner':                           # disc 0 passes over the corner of a held box 1 on the straight line y = corner + gap + R, x from the box side (q < 0) into the open
        k = np.array([4.03, 2.27]); return [body(disc(fine=(-PI/2, .5, .004)), k+[q, R+HOLE]), body(box(), k-[1., .8])]
    if t[0] == 'strand': k = np.array([4.03, 2.57]); return [body(disc(fine=(-PI/2, .5, .004)), k+[q, R+HOLE]), body(box(.05, 2.), k-[0., 1.])]
    raise KeyError(test)
def one(test, q, point='REST', dt=DT, old=False):
    q = float(q); rho = POINT[point]/dt; B = _bodies(test, q); L = loads(B); d = dict(name='%s@%.6g-%s' % (test, q, point), kind='film' if len(B) > 1 else 'dense' if rho else 'box', room=list(ROOM), mu=1., rho=rho, bodies=B, loads=L)
    if old: L.append(dict(name='old')); n = '%s-%g' % ({'disc-x': 'ball', 'disc-y': 'ball', 'box-x': 'box', 'box-y': 'box', 'box-t': 'tilt'}[test[6:]], POINT[point]); V = [math.cos(.3), math.sin(.3), 0.] if test == 'sweep-box-t' else [1., 0., 0.]; d['hold'] = dict(body=0, loads=['0x', '0y', '0t'], V=V, read='force')
    S = Scene(d); S.test, S.q = test, q
    if old: S.old = Shift(field(n), S.bodies[0].pose.c-C0)
    return S
_F = {}
def field(n):
    if n not in _F: _F[n] = scene8.Field(os.path.join(HERE, 'old', n+'.npz'))
    return _F[n]
PLACES = {**{'sweep-%s' % t: np.arange(64)/64 for t in ('box-x', 'box-y', 'box-t', 'disc-x', 'disc-y', 'box-floor')}, 'sweep-box-turn': np.arange(64)/64*PI/2, 'pair': SMALL, 'corner': FIN, 'strand': FIN}
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)      # way, speed: smooth start
def march(test, point='FLAGSHIP'):
    k = test.split('-'); m = dict(name=test, room=ROOM, rho=POINT[point], point=point, dts=(.05, .025, .0125))
    if k[0] in ('glide', 'spin'):
        P = disc() if k[1] == 'disc' else box(); c = np.array([3.65, .82 if k[-1] == 'floor' else 3.05]); V = np.array([1., 0, 0] if k[0] == 'glide' else [0, 0, 1.]); c = C0 if k[0] == 'spin' else c; q0 = np.r_[c, 0.]
        return dict(m, T=1., V=V, bodies=[dict(kind='told', rest=P)], pose=lambda t: q0+ramp(t)[0]*V, rate=lambda t: ramp(t)[1]*V)
    if test == 'release': return dict(m, T=2., bodies=[dict(kind='soft', rest=box(), c=np.array([3.87, 3.06]), F0=np.array([[1., .2], [0., 1.]]), G=1000., rb=1.)], end='rest shape, at rest, energy 0')
    raise KeyError(test)
MARCHES = ('glide-disc', 'glide-box', 'glide-box-floor', 'spin-disc', 'spin-box', 'release')
def resistance(S, P):                              # forces and torques on all bodies per unit speed and turning rate (rows: force on 0x, 0y, 0t, 1x, ...) from a power matrix P
    k = np.concatenate([[1, 1, b.J/b.area] for b in S.bodies]); n = len(k); P = (P+P.T)/2; return np.linalg.inv(P[:n, :n])*k*k[:, None]
def holding(S, P):                                 # force x, y and torque that hold the body at speed S.hold V when the matter brings the old flow
    import score8; return score8.held(S, np.asarray(P, float))
def read(test, X):                                 # what is read, one Rec each. X: resistance (or the holding force). -> {name: F}
    X = np.asarray(X); t = test.split('-')[0]
    if X.ndim == 1: return dict(hold=X[:2])
    if t == 'pair': f = lambda v: X[3:5, 3:5]@v; return dict(slide=f(PAIR_T), press=f(PAIR_N), turn=X[5:6, 5])          # disc 1 moves, disc 0 is held: force (torque) on disc 1
    return dict(x=X[:2, 0], y=X[:2, 1], turn=X[2:3, 2])          # body 0 moves, a second body is held
def truth(test, point, name=None, dt=.0125, f='1', order=2):      # reference (q or t, F). name: x, y, turn, slide, press, hold; marches: none. order=1, dt=.05 or .025: a perfect form with plain backward steps of that size
    d = os.path.join(HERE, 'refs')
    if test in MARCHES and point == 'HARD' and order == 2:         # R9REF's (its judge_pct says how good); a launch needs these files beside: refs/r9ref/
        g = [f for f in (os.path.join(d, 'r9ref', '%s_1000.json' % test), os.path.join(HERE, '../../r9ref/refs/%s_1000.json' % test)) if os.path.exists(f)][0]; z = json.load(open(g)); F = np.array(z['F'], float).reshape(len(z['t']), -1); return np.array(z['t']), F[:, 2:3] if test.startswith('spin') else F[:, :2]
    if test in MARCHES: z = np.load(os.path.join(d, '%s-%s-%g-%s-0.3-%d.npz' % (test, point, dt, f, order))); return z['t'], z['F'][:, 2:] if test.startswith('spin') else z['F'][:, :2]
    z = np.load(os.path.join(d, '%s-%s%s.npz' % (test, point, '-old' if name == 'hold' else ''))); return z['q'], np.array([read(test, X)[name] for X in z['X']])
if __name__ == '__main__':
    for t in PLACES:
        for q in PLACES[t][[0, -1]]: S = one(t, q); print(S.name, [len(b.outline) for b in S.bodies], [round(float(z), 4) for b in S.bodies for z in b.pose.c])
