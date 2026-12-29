"""Scenes in words that know no mesh; both programs read them. Room 8 x 6 x 6, mirror plane y = 3.
A body: kind, ratio (stiffness x step / viscosity), centre, tilt about y, sizes. 'round': balls with centres on a line of length L along the own first axis, radii r1 to r2. 'ring': R0, r2, own third axis its axis.
'block': half sizes. 'blob': surface |q| = R (1 + n.A n + T:nnn), n = q/|q|. 'helix': thread r on radius a, pitch p, turns; own first axis its axis, ball ends.
core: a stiffer part: dict(ball=radius, ratio) at the centre, dict(rod=radius, ratio) (capsule on the same line), dict(cut=X0, ratio) (all with own first coordinate under X0).
laws=1: loads that push on SLOPES of the speed: work = integral of S : grad v (S not symmetric for a turning force, symmetric for a stretch at rest)."""
import numpy as np, json
def u(r, a, b, d=3): return round(float(r.uniform(a, b)), d)
def ratio(r, a=0., b=4.): return round(float(10**r.uniform(a, b)), 1)
def rho(n, A, T): return 1 + np.einsum('...i,ij,...j->...', n, A, n) + np.einsum('...i,...j,...k,ijk->...', n, n, n, T)
def coef(r, amp):
    """random even-in-y shape numbers, no mean part of degree two, greatest height `amp` over the sphere"""
    A = np.zeros((3, 3)); a, b, c = r.normal(size=3); A[0, 0], A[2, 2], A[1, 1] = a, b, -a - b; A[0, 2] = A[2, 0] = c; T = np.zeros((3, 3, 3)); import itertools
    for t, v in zip([(0, 0, 0), (0, 0, 2), (0, 2, 2), (2, 2, 2), (0, 1, 1), (1, 1, 2)], r.normal(size=6)):
        for q in set(itertools.permutations(t)): T[q] = v / 2
    n = r.normal(size=(4000, 3)); n /= np.linalg.norm(n, axis=1)[:, None]; h = np.abs(rho(n, A, T) - 1).max(); return (A * amp / h).round(5).tolist(), (T * amp / h).round(5).tolist()
def volume(s):
    k = s['kind']
    if k == 'block': return 8 * float(np.prod(s['half']))
    if k == 'ring': return 2 * np.pi**2 * s['R0'] * s['r']**2
    if k == 'helix': g = np.hypot(2 * np.pi * s['a'], s['p']); return np.pi * s['r']**2 * g * s['turns'] + 4 / 3 * np.pi * s['r']**3
    if k == 'blob':
        a, w = np.polynomial.legendre.leggauss(40); f = np.arange(80) * np.pi / 40; c, f = np.meshgrid(a, f, indexing='ij'); q = np.sqrt(1 - c * c); n = np.stack([q * np.cos(f), q * np.sin(f), c], -1); return float((w[:, None] * rho(n, np.array(s['A']), np.array(s['T']))**3).sum() * np.pi / 40 * s['R']**3 / 3)
    r1, r2, L = s['r1'], s['r2'], s['L']
    if not L: return 4 / 3 * np.pi * r1**3
    e = (r1 - r2) / L; c = np.sqrt(1 - e * e); q1, q2 = r1 * c, r2 * c; cap = lambda R, h: np.pi * h * h * (3 * R - h) / 3; return np.pi / 3 * (L + (r2 - r1) * e) * (q1 * q1 + q1 * q2 + q2 * q2) + cap(r1, r1 + r1 * e) + cap(r2, r2 - r2 * e)
def corevolume(s):
    c = s['core']
    if 'ball' in c: return 4 / 3 * np.pi * c['ball']**3
    if 'rod' in c: return np.pi * c['rod']**2 * s['L'] + 4 / 3 * np.pi * c['rod']**3
    return 2 / 3 * np.pi * s['r1']**3 + np.pi * s['r1']**2 * (c['cut'] + s['L'] / 2)   # straight rods only, cut between the two centres
def draw(seed):
    r = np.random.default_rng([seed, 77]); S = {}; cen = lambda: (u(r, 3.7, 4.3), 3., u(r, 2.8, 3.2)); t = lambda: u(r, .1, 1.2)
    put = lambda n, **k: S.__setitem__(n, dict(dict(al=0., c=cen(), tilt=t()), **k))
    for i in (1, 2): R = u(r, .6, 1.1); put('ball%d' % i, kind='round', ratio=ratio(r), r1=R, r2=R, L=0., **(dict(al=1000.) if i == 2 else {}))
    for i in (1, 2): R = u(r, .2, .45); put('caps%d' % i, kind='round', ratio=ratio(r), r1=R, r2=R, L=u(r, 1.5, 3.))
    for i in (1, 2, 3): put('tail%d' % i, kind='round', ratio=ratio(r, 1.5) if i == 3 else ratio(r), r1=u(r, .3, .5), r2=u(r, .04, .15), L=u(r, 2., 3.2), **(dict(al=1000.) if i == 3 else {}))
    for i in (1, 2): A, T = coef(r, u(r, .15, .28)); put('blob%d' % i, kind='blob', ratio=ratio(r), R=u(r, .75, 1.), A=A, T=T)
    put('ring', kind='ring', ratio=ratio(r), R0=u(r, 1., 1.2), r=u(r, .22, .3))
    hard = lambda: ratio(r, 3., 4.)
    R = u(r, .8, 1.1); put('magball', kind='round', ratio=ratio(r, 1., 2.3), r1=R, r2=R, L=0., core=dict(ball=round(R * u(r, .35, .6), 3), ratio=hard()), laws=1)
    R = u(r, .4, .5); put('magrod', kind='round', ratio=ratio(r, 1., 2.3), r1=R, r2=R, L=u(r, 1.5, 2.5), core=dict(rod=round(R * u(r, .4, .6), 3), ratio=hard()), laws=1)
    for n, on, a, b in (('headon', 1, 3., 4.), ('headoff', 0, 3., 4.), ('twosoft', 0, 1.7, 2.3)):
        R, L = u(r, .35, .5), u(r, 1.8, 2.8); half = L / 2 + R; m = int(np.ceil(4 * (half + 1) - 1e-6)); m += m % 2; g = 2 * (half + 1) / m; k = int(r.integers(-1, 1)); put(n, kind='round', ratio=ratio(r, 1., 1.7), r1=R, r2=R, L=L, core=dict(cut=(k if on else k + .5) * g, ratio=ratio(r, a, b)))
    put('lawblock', kind='block', ratio=ratio(r, 1., 3.), half=(u(r, .8, 1.2), u(r, .6, .9), u(r, .45, .7)), laws=1); put('lawtail', kind='round', ratio=ratio(r, 1., 3.), r1=u(r, .35, .5), r2=u(r, .08, .15), L=u(r, 2., 3.), laws=1); return S
KNOWN = dict(kball=dict(kind='round', ratio=100., c=(3.87, 3, 3.06), tilt=0., r1=1., r2=1., L=0., al=0., laws=1), kblob=dict(kind='blob', ratio=100., c=(3.87, 3, 3.06), tilt=.4, R=.9, al=0., A=[[.12, 0, .08], [0, -.1, 0], [.08, 0, -.02]], T=np.zeros((3, 3, 3)).tolist(), laws=1), kblock=dict(kind='block', ratio=100., c=(3.87, 3, 3.06), tilt=.35, half=(1, .8, .6), al=0., laws=1), kjoin=dict(kind='round', ratio=30., c=(3.87, 3, 3.06), tilt=.35, r1=.4, r2=.4, L=2., al=0., core=dict(cut=0., ratio=1e4)), kmag=dict(kind='round', ratio=100., c=(3.87, 3, 3.06), tilt=0., r1=.45, r2=.45, L=2., al=0., core=dict(rod=.2, ratio=1e4), laws=1),
    helix=dict(kind='helix', ratio=100., c=(4., 3, 3.), tilt=0., r=.3, a=1., p=2.1, turns=2., al=0.))
for q_ in (1., 1e4): KNOWN['kball%g' % q_] = dict(KNOWN['kball'], ratio=q_)
def get(name):
    if name in KNOWN: return KNOWN[name]
    return json.load(open('scenes.json'))[name]
AX = dict(spin_y=((0, 0, 1), (0, 0, 0), (-1, 0, 0)), shear_xz=((0, 0, 1), (0, 0, 0), (1, 0, 0)), stretch_z=((-1, 0, 0), (0, -1, 0), (0, 0, 2)), spin_z=((0, -1, 0), (1, 0, 0), (0, 0, 0)), shear_xy=((0, 1, 0), (1, 0, 0), (0, 0, 0)))
ODD = {'push_y', 'spin_z', 'shear_xy', 'tq_x', 'tq_z', 'core_tq_z'}
def axes(s): t = s['tilt']; return np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])      # columns: own axes in the room
def loads(s):
    """name -> dict(part 'all' or 'core', f0, A (force = f0 + A (x - c)), sq (extra force sq[0] (a.(x - c))^2 - sq[1]) along sq[2]), S0, S1, a (stress S0 + S1 a.(x - c)))"""
    Q = axes(s); V = volume(s); o = {}; e, f = Q[:, 0], Q[:, 2]
    def add(n, part, V): 
        for k, v in dict(push_x=(1, 0, 0), push_y=(0, 1, 0), push_z=(0, 0, 1)).items(): o[n + k] = dict(part=part, f0=np.array(v) / V)
        for k, A in AX.items(): o[n + k] = dict(part=part, A=np.array(A, float) / V)
    add('', 'all', V); eps = lambda k: np.array([[0, -(k == 2), k == 1], [k == 2, 0, -(k == 0)], [-(k == 1), k == 0, 0]], float) / 2     # work of eps(k) = turning force about k times half the curl
    if s.get('L') and not s.get('core'): L = s['L']; o['bend'] = dict(part='all', sq=(12 / L**2 / V, 1 / V, f, e))
    if s.get('core'):
        q = {}; o, q = q, o; add('core_', 'core', corevolume(s)); q.update({k: v for k, v in o.items() if k in ('core_push_x', 'core_push_z', 'core_spin_y', 'core_stretch_z')}); o = q
        if s.get('laws'): o.update(core_tq_y=dict(part='core', S0=eps(1) / corevolume(s)), core_tq_z=dict(part='core', S0=eps(2) / corevolume(s)))
    elif s.get('laws'):
        for k in range(3): o['tq_' + 'xyz'[k]] = dict(part='all', S0=eps(k) / V)
        o.update(tqv_y=dict(part='all', S1=eps(1) / V, a=e), st_long=dict(part='all', S0=(np.outer(e, e) - np.eye(3) / 3) / V), st_bend=dict(part='all', S1=np.outer(e, e) / V, a=f), st_shear=dict(part='all', S0=(np.outer(e, f) + np.outer(f, e)) / 2 / V))
    return o
if __name__ == '__main__':
    import sys; S = draw(int(sys.argv[1])); json.dump(S, open('scenes.json', 'w'), indent=0); [print(k, {a: b for a, b in v.items() if a not in 'AT'}, 'V %.4f' % volume(v), len(loads(v))) for k, v in S.items()]
