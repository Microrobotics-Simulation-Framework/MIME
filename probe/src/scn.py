"""Own random plane scenes for slopes. scene k at place s: at(k, s) -> scene dict of iface.py; one moving body, one shape or motion number s.
s is a length: the fastest point of the outline moves by s. All parts are drawn once from SEED; s runs over [0, 1], one outer cell at h = 1."""
import math, numpy as np, iface
from iface import wall, rect, ledges, LEFT, RIGHT
SEED = 771204; LX, LY = 6., 4.5
N = dict(film=11, slot=9, free=10, birth=10); GRP = [g for g, n in N.items() for _ in range(n)]
PAR = dict(film=('along', 'away', 'size', 'angle', 'shape'), slot=('width', 'along', 'up', 'angle', 'width', 'shape'), free=('along', 'up', 'angle', 'size', 'shape'), birth=('along', 'along', 'angle', 'along', 'shape'))
def lg(r, a, b): return float(10**r.uniform(np.log10(a), np.log10(b)))
def draw(k):
    r = np.random.default_rng([SEED, k]); g = GRP[k]; j = k-GRP.index(g); d = dict(k=k, g=g, par=PAR[g][j % len(PAR[g])], phi=0. if j % 2 else float(r.uniform(.1, .75)), off=r.uniform(0, 1, 2).tolist())
    d['kind'] = ('box', 'poly', 'disc')[int(r.choice(3, p=(.5, .3, .2)))] if d['par'] in ('along', 'away', 'up', 'size', 'width') else ('box', 'poly')[int(r.integers(2))]
    d['a'] = float(r.uniform(1.0, 1.6)); d['b'] = float(r.uniform(.5, .95)); d['th'] = float(r.uniform(.02, .2)) if g == 'film' else float(r.uniform(0, 3)) if g == 'free' else float(r.uniform(-.25, .25)); n = int(r.integers(3, 7)); d['z'] = np.sort((np.arange(n)+r.uniform(-.2, .2, n))*2*np.pi/n).tolist(); d['rad'] = float(r.uniform(.55, .8)); d['iv'] = int(r.integers(n))
    d['gap'] = lg(r, .02, .2); d['t'] = lg(r, .08, .5); d['post'] = float(r.uniform(1.2, 1.9)); d['dir'] = [[1., 0.], [0., 1.]][int(r.integers(2))]; d['x'] = float(r.uniform(2.4, 3.2)); d['y'] = float(r.uniform(1.5, 2.4)); d['wid'] = lg(r, .1, .35); d['load'] = float(r.uniform(0, 6.28)); d['two'] = bool(j % 2); return d
def raw(d, s):
    """outline about its own centre, turned; a disc is [x, y, r]"""
    p = d['par']; e = lambda q: s if p == q else 0.
    if d['kind'] == 'disc': return np.array([0., 0., d['rad']-.25+e('size')*.6])
    if d['kind'] == 'box': a, b = d['a'], d['b']; f = .6*e('size')/math.hypot(.5, .5*b/a); a, b = a+f, b*(1+f/a); t = .3*e('shape'); V = np.array([[-a/2-t, -b/2], [a/2+t, -b/2], [a/2-t, b/2], [-a/2+t, b/2]])
    else: z = np.array(d['z']); q = np.full(len(z), d['rad']); q += .6*e('size'); q[d['iv']] += .4*e('shape'); V = q[:, None]*np.stack([np.cos(z), np.sin(z)], 1)
    th = d['th']+e('angle')/np.hypot(*V.T).max()*(1. if d['g'] != 'film' else .5); c, q = math.cos(th), math.sin(th); return V@np.array([[c, q], [-q, c]])
def low(d, ax=1, sg=-1):
    """farthest reach of the outline in one direction over the whole line of s, without the shift of a motion"""
    m = -np.inf
    for s in np.linspace(0, 1, 41): v = raw(d, s); m = max(m, sg*v[ax]+v[2] if v.ndim == 1 else (sg*v[:, ax]).max())
    return m
def parts(d, s):
    """wall, body outline, second fixed solid, in the room's own frame"""
    g, p = d['g'], d['par']; e = lambda q: s if p == q else 0.; W = wall(rect(0, 0, LX, LY)); F = None; v = raw(d, s)
    if g == 'film': c = [d['x']+e('along'), d['gap']+low(d)+e('away')]
    elif g == 'free': c = [d['x']-.4+.8*e('along')+0, d['y']+.8*e('up')]
    elif g == 'slot':
        x = 4.; w = d['wid']+e('width'); y = d['post']; W = ledges(LX, LY, [(x, x+d['t'], y, 'low'), (x, x+d['t'], LY-y-w, 'up')], [LEFT(LY), RIGHT(LX, LY)]); c = [x-.12-d['gap']-low(d, 0, 1)-(1-e('along') if p == 'along' else 0), y+.1+(e('up')-.5 if p == 'up' else 0)]
    else:                                                       # the right end of the body passes over a fixed end
        x = 3.6; y = d['post']-.3; u = low(d); q = low(d, 0, 1)
        if d['two']: W = ledges(LX, LY, [(x, x+d['t'], y, 'low')])
        else: F = rect(x, y-.5, x+.8, y)
        c = [x-q-.45+e('along')+(.75 if p != 'along' else 0), y+d['gap']+u]
    v = v+np.array([*c, 0.]) if v.ndim == 1 else v+c; return W, v, F, c
def at(k, s, d=None):
    d = d or draw(k); W, v, F, c = parts(d, s); o = [dict(iface.disc(v[:2], v[2], 0)) if v.ndim == 1 else dict(body=0, ref=list(map(float, c)), disc=None, rim=[v.tolist()], conv=[v.tolist()])]
    if F is not None: o.append(dict(body=-1, ref=np.mean(F, 0).tolist(), disc=None, rim=[F], conv=[F]))
    sc = iface.scene('s%d' % k, d['g'], W, o); return iface.turned(sc, d['phi'], [LX/2, LY/2]) if d['phi'] else sc
def goal(d):
    """('drag', unit speed) or ('free', load): the number is the drag at unit speed, or the power of the load on the free body, f R^-1 f"""
    c, q = math.cos(d['phi']), math.sin(d['phi']); T = lambda a, b: np.array([c*a-q*b, q*a+c*b, 0.])
    return ('free', T(math.cos(d['load']), math.sin(d['load']))) if d['g'] == 'free' else ('drag', T(*(d['dir'] if d['g'] != 'slot' else (1., 0.))))
S0 = .00371
def line(h, n=33): return [S0*h+h*(1-2*S0)*i/(n-1) for i in range(n)]
if __name__ == '__main__':
    for k in range(len(GRP)):
        d = draw(k); g = [iface.check(at(k, s, d)) for s in np.linspace(0, 1, 9)]; print(k, d['g'], d['par'], d['kind'], 'phi %.2f gap %.3f' % (d['phi'], d['gap']), [q[0] for q in g if q[0]][:1], 'clear %.3f..%.3f' % (min(min(q[1]) for q in g), max(min(q[1]) for q in g)))
