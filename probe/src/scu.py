"""more plane scenes drawn from a seed. at rest: scu-SEED-NAME; marches: scm-SEED-NAME"""
import math, numpy as np, mscene as ms
from mscene import *
from mfresh import push
R0 = np.array(PLAIN, float)
def ribbon(M, t):
    M = np.asarray(M, float); d = np.diff(M, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1); N = [n[0]]+[(a+b)/(1+a@b) for a, b in zip(n[:-1], n[1:])]+[n[-1]]; N = np.array(N)*t/2; return np.concatenate([M-N, (M+N)[::-1]])
def pie(c, deg, r, turn): k = max(2, int(math.ceil(deg/60))); a = turn+np.radians(np.linspace(0, deg, k+1)); return np.concatenate([[c], np.asarray(c)+r*np.stack([np.cos(a), np.sin(a)], 1)])
def lean(x, foot, a1, a2, l1, l2, y=0.):
    """foot on the floor, sides leaning out over it: angle inside the body a1 at the left foot end, a2 at the right (degrees); tops joined by a straight side"""
    p, q = math.radians(180-a2), math.radians(180-a1); return np.array([[x-foot/2, y], [x+foot/2, y], [x+foot/2+l2*math.cos(p), y+l2*math.sin(p)], [x+foot/2+.5*l2*math.cos(p), y+l2*math.sin(p)+.3], [x-foot/2-.5*l1*math.cos(q), y+l1*math.sin(q)+.3], [x-foot/2-l1*math.cos(q), y+l1*math.sin(q)]])
def rest(seed):
    S = {}; r = np.random.default_rng([seed, 21]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); down = lambda P, x, g: push(P+[x, 2.3], [R0], (0, -1), g)
    def new(name, bodies, open=(), **kw): q = np.random.default_rng([seed, len(S), 23]); S[name] = scene(name, PLAIN, bodies, open, th=float(q.uniform(-.6, .6)), sh=(float(q.uniform(.5, 1.5)), float(q.uniform(.5, 1.5))), **kw)
    for i, (a, b) in enumerate(((20, 30), (30, 45), (45, 60), (60, 90), (90, 121))):                       # N: round bodies of 20 to 120 sides
        n = int(r.integers(a, b)); new('N_round%d' % i, [(down(rot(disc(0, 0, u(.35, .6), n), u(0, 1)), u(2.4, 3.6), lg(.02, .2)), mat(lg(1, 1e4)))])
    for i, (a, b) in enumerate(((20, 60), (60, 121))): n = int(r.integers(a, b)); t = 2*math.pi*np.arange(n)/n; new('N_oval%d' % i, [(down(rot(np.stack([u(.5, .8)*np.cos(t), u(.15, .3)*np.sin(t)], 1), u(-.4, .4)), u(2.4, 3.6), lg(.02, .2)), mat(lg(1, 1e4)))])
    for i, (a, b) in enumerate(((148, 156), (156, 164), (164, 172))): new('W_lean%d' % i, [(lean(u(2.8, 3.2), u(.5, .9), u(95, 150), u(a, b), u(.3, .6), u(.6, 1.)), mat(lg(1, 100)))])         # W: leaning over the floor it stands on
    R, c = u(.45, .7), math.radians(u(125, 155)); n = int(r.integers(24, 60)); t = np.linspace(-math.pi/2+math.pi-c, 1.5*math.pi-math.pi+c, n) ; new('W_cap', [(np.stack([3+R*np.cos(t), R*(np.sin(t)-math.sin(t[0]))], 1), mat(lg(1, 100)))])          # a drop of tissue sitting on the floor
    t, a, b, f = lg(.05, .12), math.radians(u(12, 30)), math.radians(u(12, 30)), u(.2, .4); l = u(.6, .9); P = ribbon([[3-f-l*math.cos(a), t/2+l*math.sin(a)], [3-f, t/2], [3+f, t/2], [3+f+l*math.cos(b), t/2+l*math.sin(b)]], t); P[1, 1] = P[2, 1] = 0.; new('W_sheet', [(P, mat(lg(1, 100)))])
    y = u(.5, .8); new('W_plate', [(lean(3., u(.5, .9), u(150, 165), u(150, 165), .7, .7, y), mat(lg(1, 100))), (np.array([[1.2, y-.2], [4.8, y-.2], [4.8, y], [1.2, y]]), mat(None))])
    a = u(335, 352); w = u(0, 6); new('X_sliver', [(pie([3, 2.2], a, .8, w), mat(1.)), (pie([3, 2.2], (360-a)*.5, .8, w-math.radians((360-a)*.5)), mat(lg(1e2, 1e6)))])      # X: two bodies touching
    a = u(40, 140); w = u(0, 6); new('X_pies', [(pie([3, 2.2], a, .8, w), mat(lg(1, 10))), (pie([3, 2.2], u(30, 170), .8, w+math.radians(a)), mat(lg(10, 1e6)))])
    t = lg(.05, .1); x = u(2.6, 3.4); new('X_sheet_on', [(bar(3, .8, 2.4, .5), mat(lg(1, 10))), (bar(x, 1.05+t/2, u(1.4, 2.), t), mat(lg(10, 1e3)))])
    h = lg(.03, .1); new('X_film', [(lean(3, .6, 120, 130, .5, .5, 1.5), mat(lg(1, 100))), (bar(u(2.6, 3.4), 1.25-h/2+.25-h/2, 2., h), mat(lg(1, 100)))]) if False else new('X_stand', [(lean(3, u(.4, .8), u(95, 150), u(95, 150), .5, .5, 1.3), mat(lg(1, 100))), (bar(u(2.8, 3.2), 1.1, 2.4, .4), mat(lg(1, 1e3)))])
    P = rot(disc(0, 0, .45, 24), 0)+[2.55, 1.9]; Q = disc(0, 0, .45, 24); Q = Q+[P[:, 0].max()-Q[:, 0].min(), 1.9]; new('X_point', [(P, mat(lg(1, 10))), (Q, mat(lg(10, 1e3)))], tag='extreme')
    return S
def paths(seed):
    """R: a box closes on the floor to a gap, then turns back, slides, or stops; steps a fifth of the way each"""
    M = {}; r = np.random.default_rng([seed, 22]); u = lambda a, b: float(r.uniform(a, b)); kw = dict(th=u(-.5, .5), sh=(u(.5, 1.5), u(.5, 1.5))); L, t, x = u(1.4, 2.), u(.6, 1.), u(2.6, 3.4); tl = u(.2, .8)
    for g, s in ((.01, 'p01'), (.04, 'p04'), (.002, 'p002')):
        for w, d in dict(back=(0, 1.), slide=(1., 0), stop=(0, 0)).items():
            for a in (30., 300.):
                v = g/5; o = []; P = bar(x, 2*g+t/2, L, t); p = np.zeros(2)
                for i in range(10):
                    q = np.array([0, -1.]) if i < 5 else np.array(d); p = p+v*q; o.append(scene('R', PLAIN, [(P+p, mat(None))], (), mat(1., rho=a*v), a=1/v, given=[[*rot([q], kw['th'])[0].tolist(), 0.]], noload=True, **kw))
                M['R_%s_%s_%d' % (w, s, a)] = o
    return M
