"""gen8.py: makes the plane scenes of round 8. make(kind, seed) draws one; make(kind, None, name=..., par=value, ...) sets it by hand. Seeds under 1000 are practice; the scorers draw 1000 and more after a form is frozen.
python gen8.py KIND SEED [KIND SEED ...]  writes scenes/KIND-SEED.json;  python gen8.py core  writes the fixed set. References: ref8.py."""
import sys, os, json, math, numpy as np
from scene8 import Pose, area, inpoly
import film8
HERE = os.path.dirname(os.path.abspath(__file__)); C0 = (4.15, 3.05); PI = math.pi
def box(A, H): return np.array([[-A/2, -H/2], [A/2, -H/2], [A/2, H/2], [-A/2, H/2]])
def disc(R, n=160): t = 2*PI*np.arange(n)/n; return R*np.c_[np.cos(t), np.sin(t)]
def cut(P, m): o = []; [o.extend(a+(b-a)*i/k for i in range(k)) for a, b in zip(P, np.roll(P, -1, 0)) for k in [max(1, int(np.ceil(np.hypot(*(b-a))/m-1e-9)))]]; return np.array(o)
def slotted(A, H, w, c, y, end='flat'):            # block with a slot from the top down to height y; end: flat, round, or sharp (a notch: w = mouth, tip = place of the tip)
    if end == 'flat': low = [[c+w/2, y], [c-w/2, y]]
    elif end == 'round': a = PI*np.arange(0, 33)/32; low = [[c+w/2*np.cos(q), y+w/2-w/2*np.sin(q)] for q in a]
    else: low = [[c+end*w, y]]
    return np.array([[-A/2, -H/2], [A/2, -H/2], [A/2, H/2], [c+w/2, H/2]]+low+[[c-w/2, H/2], [-A/2, H/2]])
def body(rest, pose, stiff, rho=0., K=None):
    p = Pose(pose); P = np.asarray(rest, float); P = cut(P, .03) if p.bent else P; return dict(outline=p.fwd(P)[0].tolist(), rest=P.tolist(), pose=pose, stiff=stiff, rho=float(rho), K=K)
def rigid(c, th=0.): return dict(type='rigid', c=[float(v) for v in c], th=float(th))
def bent(c, th, L, **k): return dict(type='bent', c=[float(v) for v in c], th=float(th), L=float(L), **{a: float(b) for a, b in k.items()})
def g_(v): return '%.17g' % v
def basic(bodies, extra=()):
    """loads of every body, each of total size 1: push x, push y, turn; if soft also stretch and bend; if squeezable also press together"""
    L = []
    for i, b in enumerate(bodies):
        A, c, J = area(b['outline']); a, cx, cy = '(1/%s)' % g_(A), '(x-%s)' % g_(c[0]), '(y-%s)' % g_(c[1]); add = lambda n, f: L.append(dict(name='%d%s' % (i, n), parts=[dict(body=i, f=f)])); add('x', [a, '0']); add('y', ['0', a]); add('t', ['-%s*%s' % (cy, a), '%s*%s' % (cx, a)])
        if b['stiff'] != 'rigid':
            th = b['pose']['th']; t, n = (math.cos(th), math.sin(th)), (-math.sin(th), math.cos(th)); q = (np.array(b['outline'])-c)@np.array(t); Lc = q.max()-q.min(); s = '(6*((%s*%s+%s*%s)/%s)**2-.5)' % (g_(t[0]), cx, g_(t[1]), cy, g_(Lc)); add('s', ['%s*%s' % (cx, a), '-%s*%s' % (cy, a)]); add('b', ['%s*%s*%s' % (g_(n[0]), s, a), '%s*%s*%s' % (g_(n[1]), s, a)])
            if b['K'] is not None: add('p', ['-2*%s*%s' % (cx, a), '-2*%s*%s' % (cy, a)])
    return L+list(extra)
def pry(i, b, c, y0, y1):                          # told beside: both sides of a slot pushed apart, more towards the mouth
    o = Pose(b['pose']); e = o.fwd([[1., 0]])[0][0]-o.c; u = o.fwd([[0, 1.]])[0][0]-o.c; m, q = o.fwd([[c, y0]])[0][0], 1/(y1-y0); s = '((%s*(x-%s)+%s*(y-%s))*%s)' % (g_(u[0]), g_(m[0]), g_(u[1]), g_(m[1]), g_(q)); f = lambda v: dict(body=i, f=['%s*%s' % (g_(v*e[0]), s), '%s*%s' % (g_(v*e[1]), s)], clip=[[v*e[0], v*e[1], float(v*e@m)], [u[0], u[1], float(u@m)]]); return dict(name='pry', main=False, parts=[f(1.), f(-1.)])
def scene(name, kind, bodies, loads=None, rho=0., room=(8., 6.), **k): return dict(name=name, kind=kind, room=list(room), mu=1., rho=float(rho), bodies=bodies, loads=loads or basic(bodies), **k)
def dist(P, Q):
    f = lambda P, Q: min(np.hypot(*(P-(a+np.clip(((P-a)@(b-a))/((b-a)@(b-a)), 0, 1)[:, None]*(b-a))).T).min() for a, b in zip(Q, np.roll(Q, -1, 0))); return min(f(P, Q), f(Q, P))
def beside(fixed, rest, th, u, g):                 # middle of a second body pushed along u until the least gap is g
    lo, hi = 0., 6.; F = np.array(fixed); c = area(F)[1]
    for _ in range(45):
        t = (lo+hi)/2; P = Pose(rigid(c+t*u, th)).fwd(rest)[0]; bad = inpoly(P, F).any() or inpoly(F, P).any() or dist(P, F) < g
        if bad: lo = t
        else: hi = t
    return c+hi*u
KINDS = ('disc', 'box', 'slot', 'round', 'notch', 'sheet', 'hairpin', 'swim', 'floor', 'pair', 'joined', 'squeeze', 'law', 'dense', 'film')
def make(kind, seed, name=None, **p):
    r = np.random.default_rng([8, seed or 0, KINDS.index(kind)]); G = lambda k, v: p[k] if k in p else v; name = name or '%s-%d' % (kind, seed); u = r.uniform; lg = lambda a, b: float(10**u(a, b)); sf = lambda a, b: float('%.4g' % lg(a, b)); c = np.array(G('c', np.array(C0)+u(-.3, .3, 2))); dense = G('rho', sf(2, 4) if r.random() < .4 else 0.); th = G('th', u(0, 2*PI)); turned = kind
    if kind == 'disc': return scene(name, kind, [body(disc(G('R', u(.4, 1.))), rigid(c), G('stiff', 'rigid' if r.random() < .6 else sf(0, 5)))], rho=dense)
    if kind == 'box': return scene(name, kind, [body(box(G('A', u(.8, 2.4)), G('H', u(.5, 1.4))), rigid(c, G('th', 0. if r.random() < .5 else th)), G('stiff', 'rigid' if r.random() < .6 else sf(0, 5)))], rho=dense)
    if kind in ('slot', 'round', 'notch'):
        A, H = G('A', u(1.4, 2.4)), G('H', u(.8, 1.4)); w = G('w', lg(-2, -.5) if kind != 'notch' else u(.1, .8)); s = G('s', u(-A/2+.4, A/2-.4)); w = min(w, 2*(A/2-abs(s)-.12)); y = G('y', H/2-u(.3, .8)*H); y = min(y, H/2-w*.6) if kind == 'round' else y
        b = body(slotted(A, H, w, s, y, dict(slot='flat', round='round').get(kind, G('tip', u(-.3, .3)))), rigid(c, th), G('stiff', sf(1.5, 5))); return scene(name, kind, [b], basic([b], [pry(0, b, s, y, H/2)]), rho=dense)
    if kind in ('sheet', 'swim'):
        L, H = G('L', u(2., 4.)), G('H', lg(-1.5, -.6)); q = G('k0', u(-1, 1)), G('k1', u(.2, 1.2)), G('w', 2*PI/L*u(.6, 1.3)), G('p', u(0, 2*PI)); m = .75/max(abs(q[0])+abs(q[1]), 1e-9)/max(H, .3); m = min(1., m); q = (q[0]*m, q[1]*m, *q[2:]); s = G('stiff', sf(3, 6) if kind == 'swim' else sf(1, 5))
        if kind == 'swim': dense = G('rho', 0.)
        return scene(name, kind, [body(box(L, H), bent(c, G('th', u(-.6, .6)), L, k0=q[0], k1=q[1], w=q[2], p=q[3]), s)], rho=dense)
    if kind == 'hairpin': H = G('H', u(.08, .25)); b = G('b', H*u(1.75, 2.6)); L = G('L', u(2.4, 4.)); return scene(name, kind, [body(box(L, H), bent(c+[-L/5, 0], G('th', u(-.3, .3)), L, turn=G('turn', u(.85, 1.)*PI), b=b), G('stiff', sf(1.5, 5.5)))], rho=dense)
    if kind == 'floor':
        sh = G('shape', ['box', 'disc'][int(r.random() < .3)]); g = G('g', lg(-2.5, -.5)); th = G('tilt', 0. if r.random() < .4 else u(-.35, .35)); P = disc(G('R', u(.4, .9)), 400) if sh == 'disc' else box(G('A', u(1., 2.4)), G('H', u(.5, 1.2))); low = Pose(rigid((0, 0), th)).fwd(P)[0][:, 1].min(); return scene(name, kind, [body(P, rigid((c[0], g-low), th), G('stiff', 'rigid' if r.random() < .5 else sf(0, 5)))], rho=dense)
    if kind == 'pair':                             # a rigid body and a soft one side by side
        P = [disc(u(.4, .8), 240), box(u(.8, 1.6), u(.5, 1.1))][int(r.random() < .6)]; Q = [disc(u(.4, .8), 240), box(u(.8, 2.), u(.3, 1.))][int(r.random() < .7)]; P, Q = G('P', P), G('Q', Q); a = G('dir', u(0, 2*PI)); d = np.array([math.cos(a), math.sin(a)]); A = body(P, rigid(c-.7*d, G('t1', u(0, 6.28))), 'rigid'); t2 = G('t2', u(0, 6.28)); B = body(Q, rigid(beside(A['outline'], Q, t2, d, G('g', lg(-2.3, -.5))), t2), G('stiff', sf(.5, 5))); return scene(name, kind, [A, B], rho=dense)
    if kind == 'joined':                           # one joined body: a stiff or rigid head on a soft tail, sharing part of a face
        a, h, L, t = G('a', u(.7, 1.2)), G('h', u(.6, 1.2)), G('L', u(1.2, 2.2)), G('t', u(.12, .4)); v = G('off', u(-.8, .8))*(h-t)/2; H = np.array([[-a, -h/2], [0, -h/2], [0, v-t/2], [0, v+t/2], [0, h/2], [-a, h/2]]); T = np.array([[0, v-t/2], [L, v-t/2], [L, v+t/2], [0, v+t/2]]); q = rigid(c-.3*np.array([math.cos(th), math.sin(th)]), th); return scene(name, kind, [body(H, q, G('head', 'rigid' if r.random() < .6 else sf(3, 6))), body(T, q, G('stiff', sf(1, 4)))], rho=dense, welds=[[0, 1]])
    if kind == 'squeeze':                          # a block that can be squeezed; two halves of unlike K in half of the draws
        A, H = G('A', u(1.2, 2.)), G('H', u(.7, 1.2)); q = rigid(c, th); s = G('stiff', sf(0, 3)); K = G('K', sf(0, 5)); two = G('K2', sf(0, 5) if r.random() < .5 else None)
        if two is None: return scene(name, kind, [body(box(A, H), q, s, K=K)], rho=dense)
        l, m = np.array([[-A/2, -H/2], [0, -H/2], [0, H/2], [-A/2, H/2]]), np.array([[0, -H/2], [A/2, -H/2], [A/2, H/2], [0, H/2]]); return scene(name, kind, [body(l, q, s, K=K), body(m, q, s, K=two)], rho=dense, welds=[[0, 1]])
    if kind == 'law':                              # one new law, handed in as data: fibre, pores, skin
        w = G('law', ['fibre', 'pores', 'skin'][int(r.integers(3))]); P = box(G('A', u(1.2, 2.)), G('H', u(.6, 1.2))) if G('shape', 'box' if r.random() < .6 else 'disc') == 'box' else disc(u(.5, .8)); s = G('stiff', sf(0, 3)); b = body(P, rigid(c, th), s); W = G('weight', s*lg(0, 2.5) if w != 'pores' else sf(0, 3)); a, e = G('ang', u(0, PI)), G('turn', u(-1.5, 1.5)); q = '(%s+%s*(x-%s))' % (g_(a), g_(e), g_(c[0]))
        row = dict(fibre=['0', '0', 'cos(%s)**2' % q, 'cos(%s)*sin(%s)' % (q, q), 'cos(%s)*sin(%s)' % (q, q), 'sin(%s)**2' % q], skin=['0', '0', 'tx*tx', 'tx*ty', 'tx*ty', 'ty*ty'])
        laws = [dict(name=w, on='face' if w == 'skin' else 'body', body=0, weight=W, row=row[w])] if w != 'pores' else [dict(name=w, on='body', body=0, weight=W, row=[v, z, '0', '0', '0', '0']) for v, z in (('1+.5*sin(3*x)', '0'), ('0', '1+.5*sin(3*x)'))]; return scene(name, kind, [b], rho=dense, laws=laws)
    if kind == 'dense':                            # one step of .05 from a developed old flow; the force (torque) that holds the body at its speed is judged
        sh = G('shape', ['box', 'turning box', 'disc'][int(r.choice(3, p=[.4, .4, .2]))]); d = G('density', [100., 1000.][int(r.random() < .6)]); P = disc(G('R', u(.5, .9))) if sh == 'disc' else box(G('A', u(1.2, 2.2)), G('H', u(.7, 1.4))); a = G('way', u(0, 2*PI)); th = G('th', 0. if r.random() < .5 else u(0, 2*PI)); V = [0., 0., 1.] if sh == 'turning box' else [math.cos(a), math.sin(a), 0.]; b = body(P, rigid(c, th), 'rigid'); L = basic([b]); return scene(name, kind, [b], L+[dict(name='old')], rho=d/.05, old='old/%s.npz' % name, hold=dict(body=0, loads=['0x', '0y', '0t'], V=V, read='torque' if V[2] else 'force'), step=dict(density=d, dt=.05, steps=10, V=V))
    if kind == 'film': return film8.make(name, G('task', None) or film8.draw(r))
def core():
    """the fixed set, open to all; the cases that fail today are in it"""
    S = []; m = lambda k, n, **p: S.append(make(k, None, name=n, **p)); W = 1.6, 1.2
    m('disc', 'ball', R=.8, c=C0, rho=0., stiff='rigid'); m('disc', 'ball-soft', R=.8, c=C0, rho=0., stiff=100.); m('box', 'box', A=1.6, H=1.2, c=C0, th=0., stiff='rigid', rho=0.); m('box', 'box-tilt', A=1.6, H=1.2, c=C0, th=.5, stiff='rigid', rho=0.); m('box', 'block-soft', A=1.6, H=1.2, c=C0, th=.5, stiff=100., rho=2000.)
    for d in (100, 1000): m('dense', 'ball-%d' % d, shape='disc', R=.8, density=float(d), way=0., c=C0, th=0.); m('dense', 'box-%d' % d, shape='box', A=2., H=1.6, density=float(d), way=0., c=C0, th=0.); m('dense', 'turn-%d' % d, shape='turning box', A=2., H=1.6, density=float(d), c=C0, th=0.)
    m('sheet', 'sheet', L=3., H=.1, k0=.8, k1=0., c=C0, th=0., stiff=1e4, rho=0.); m('sheet', 'sheet-dense', L=3., H=.1, k0=.5, k1=.6, p=0., w=2*PI/3, c=C0, th=.3, stiff=1e3, rho=2000.); m('hairpin', 'hairpin', L=3.2, H=.12, b=.22, turn=PI, c=C0, th=0., stiff=1e4, rho=0.); m('hairpin', 'hairpin-stiff', L=3., H=.2, b=.4, turn=PI, c=C0, th=.2, stiff=3e5, rho=0.)
    m('slot', 'slot', A=2., H=1.2, w=.027, s=.2, y=-.1, c=C0, th=.4, stiff=9.6e4, rho=0.); m('slot', 'slot-thin', A=1.8, H=1., w=.012, s=-.3, y=-.3, c=C0, th=0., stiff=3e3, rho=0.); m('round', 'round', A=2., H=1.2, w=.09, s=.2, y=-.3, c=C0, th=0., stiff=2e4, rho=0.); m('round', 'round-thin', A=2., H=1.2, w=.04, s=-.3, y=0., c=C0, th=.6, stiff=5e4, rho=2000.); m('notch', 'notch', A=2., H=1.2, w=.39, s=.1, y=-.2, tip=.1, c=C0, th=.3, stiff=4.7e4, rho=0.)
    for n, t in (('rounds-1e-2', 'rr:.01:1e6:300:.4'), ('rounds-1e-4', 'rr:1e-4:1e6:1e6:.4'), ('rounds-1e-5', 'rr:1e-5:100:1e4:.4'), ('rounds-rigid-1e-5', 'rr:1e-5:1e6:1e6:.4'), ('flats-1e-3', 'duo:.001:1e6:1e6:.2'), ('flats-1e-5', 'duo:1e-5:1000:1e6:.2'), ('post', 'post:.0005:300:-.2'), ('three', 'tee:.002:1e6:1e6:1e6:.004'), ('three-soft', 'tee:5e-5:2500:42:200:5e-5'), ('end', 'edge:1e-4:1000:1e6:.02'), ('corners', 'pass:.002:300:3000:-.01'), ('rounds3', 'tri:1e-3:1e6:200:3000')): m('film', n, task=t)
    m('floor', 'floor-level', shape='box', A=2., H=1., g=.03, tilt=0., c=C0, stiff='rigid', rho=0.); m('floor', 'floor-tilt', shape='box', A=2., H=1., g=.02, tilt=.12, c=C0, stiff='rigid', rho=0.); m('floor', 'floor-soft', shape='box', A=2., H=.6, g=.03, tilt=.05, c=C0, stiff=200., rho=2000.); m('floor', 'floor-ball', shape='disc', R=.8, g=.01, tilt=0., c=C0, stiff='rigid', rho=0.)
    m('pair', 'pair', P=box(1.2, .9), Q=box(1.6, .5), dir=.3, t1=.2, t2=.5, g=.05, c=C0, stiff=100., rho=0.); m('joined', 'joined', a=.9, h=.9, L=1.8, t=.25, off=.3, th=.2, c=C0, head='rigid', stiff=300., rho=0.); m('joined', 'joined-dense', a=.9, h=.9, L=1.8, t=.25, off=0., th=.2, c=C0, head=1e5, stiff=100., rho=2000.)
    for n, K, K2 in (('squeeze-soft', 1., None), ('squeeze-mid', 100., None), ('squeeze-halves', 3., 1000.)): m('squeeze', n, A=1.6, H=.9, th=.3, c=C0, stiff=10., K=K, K2=K2, rho=0.)
    for w, v in (('fibre', 1e3), ('pores', 100.), ('skin', 100.)): m('law', 'law-'+w, law=w, shape='box', A=1.6, H=.9, th=.3, c=C0, stiff=10., weight=v, ang=.6, turn=.8, rho=0.)
    m('swim', 'swim', L=3.4, H=.3, k0=.1, k1=.8, w=2*PI/3.4, p=.5, th=0., c=C0, stiff=1e6); m('swim', 'swim-thin', L=3.4, H=.1, k0=.1, k1=.8, w=2*PI/3.4, p=.5, th=0., c=C0, stiff=1e6); return S
def save(s, d='scenes'): os.makedirs(os.path.join(HERE, d), exist_ok=True); json.dump(s, open(os.path.join(HERE, d, s['name']+'.json'), 'w'), separators=(',', ':')); print(s['name'], s['kind'], 'bodies', len(s['bodies']), 'loads', len(s['loads']), flush=True)
if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['core']: [save(s) for s in core()]
    else: [save(make(k, int(n))) for k, n in zip(a[::2], a[1::2])]
