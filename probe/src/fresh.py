"""Plane scenes drawn from a seed: shapes over a floor at a given gap, boxes in a room corner, in a narrow end, two bodies. key -> scene."""
import sys, numpy as np, iface
from iface import scene, wall, rect, poly
SEED = int(open('seed.txt').read())
def rounded(a, b, r, n=6):
    P = []
    for (x, y, t0) in ((a/2-r, -b/2+r, -np.pi/2), (a/2-r, b/2-r, 0), (-a/2+r, b/2-r, np.pi/2), (-a/2+r, -b/2+r, np.pi)): P += [[x+r*np.cos(t0+np.pi/2*k/n), y+r*np.sin(t0+np.pi/2*k/n)] for k in range(n+1)]
    return P
def low(P, t): return -(np.asarray(P)@np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]))[:, 1].min()
def left(P, t): return -(np.asarray(P)@np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]))[:, 0].min()
_r = np.random.default_rng(SEED); OFF = _r.uniform(0, 1, 2).round(3); D = {}
for k in ('level', 'turn', 'round', 'disc', 'plate', 'corner3', 'nest', 'two'): D[k] = dict(x=round(_r.uniform(3.6, 5.2), 3), a=round(_r.uniform(1.8, 2.6), 3), b=round(_r.uniform(1., 1.6), 3), t=round(_r.uniform(.08, .45), 3), d=round(_r.uniform(-.35, .35), 3))
def film(k, g, dx=0.):
    """one body at gap g over the floor"""
    d = D[k]; t = d['t'] if k == 'turn' else 0.
    if k == 'disc': r = d['b']/1.6+.1; return iface.disc((d['x']+dx, r+g), r)
    P = rounded(d['a'], d['b'], .3) if k == 'round' else rect(-d['a']/2, -.025, d['a']/2, .025) if k == 'plate' else rect(-d['a']/2, -d['b']/2, d['a']/2, d['b']/2); return poly(P, 0, (d['x']+dx, low(P, t)+g), t, (0, 0))
def make(k, g, dx=0.):
    """-> scene of kind k at gap g (dx: sideways shift); any other wall near the body moves with g too"""
    d = D[k]; P = rect(-d['a']/2, -d['b']/2, d['a']/2, d['b']/2); W = wall(rect(0, 0, 9, 6))
    if k == 'corner3': return scene(k, 't', W, [poly(P, 0, (d['a']/2+.9*g+.08+dx, d['b']/2+g), 0., (0, 0))])
    if k == 'nest': return scene(k, 't', wall(rect(0, 0, 9, d['b']+2.9)), [poly(P, 0, (d['a']/2+1.2+dx, d['b']/2+g), 0., (0, 0))])                # floor, side wall and ceiling all near
    if k == 'two':
        t = -d['t']/3; Q = rect(-.7, -.6, .7, .6); a = poly(P, 0, (2.9, low(P, 0)+.9), 0., (0, 0)); x = 2.9+d['a']/2+g+left(Q, t); return scene(k, 't', W, [a, poly(Q, 1, (x, low(Q, t)+1.1+dx), t, (0, 0))])
    return scene(k, 't', W, [film(k, g, dx)])
def moved(k, h):
    """s in [0, 1] -> scene: the gap goes from .7 to 2.2 cells, with a seeded drift sideways"""
    return lambda s: make(k, h*(.7+1.5*s), D[k]['d']*h*s)
def pose(i):
    """random pose number i: any shape, size, angle, gap .001 to 2 (even in its logarithm), place in the room, lattice corner"""
    r = np.random.default_rng([SEED, i]); s = ['box', 'round', 'disc', 'plate', 'box', 'tri'][i % 6]; g = float(np.exp(r.uniform(np.log(.001), np.log(2.)))); t = float(r.uniform(-np.pi, np.pi)) if i % 2 else float(r.normal(0, .06)); x = float(r.uniform(2.6, 6.4)); a, b = r.uniform(1.2, 2.6), r.uniform(.6, 1.6); off = r.uniform(0, 1, 2)
    if s == 'disc': q = iface.disc((x, a/2+g), a/2)
    else: P = dict(box=rect(-a/2, -b/2, a/2, b/2), round=rounded(a, b, .25*b), plate=rect(-a/2, -.05, a/2, .05), tri=[[-a/2, -b/2], [a/2, -b/2], [.1*a, b/2]])[s]; q = poly(P, 0, (x, low(P, t)+g), t, (0, 0))
    return scene('%s%d' % (s, i), 't', wall(rect(0, 0, 9, 6)), [q]), off, dict(shape=s, gap=g, turn=t)
def get(key):
    """'level:.1' or 'p7' -> scene, lattice corner"""
    if key[0] == 'p' and key[1:].isdigit(): sc, off, _ = pose(int(key[1:])); return sc, off
    k, g = key.split(':'); return make(k, float(g)), OFF
def march(n):
    """paths over 2 units of time"""
    W = wall(rect(0, 0, 9, 6)); v = lambda *a: dict(v=list(a), a=[0., 0., 0.], om=0., ph=0.)
    if n == 'fall': return scene(n, 't', W, [film('turn', 2.0)], [v(.25, -.75, 0.)], 100.)
    if n == 'level': return scene(n, 't', W, [film('level', 2.2)], [v(.3, -.75, 0.)], 100.)
    if n == 'free': m = 200*D['round']['a']*D['round']['b']; return scene(n, 't', W, [film('round', 1.6)], [dict(free=dict(mass=m, inertia=m*(D['round']['a']**2+D['round']['b']**2)/12, load=[.2*m, -1.*m, .1*m]))], 100.)
    if n == 'two': s = make('two', 2.); s['paths'] = [v(.2, 0., 0.), v(-.5, 0., .05)]; s['rho'] = 100.; return s
def carry(n):
    """one unit of time at speed about 1 in dense fluid: level box along a lattice direction, turned box, disc, level box closing its gap"""
    W = wall(rect(0, 0, 9, 6)); v = lambda *a: dict(v=list(a), a=[0., 0., 0.], om=0., ph=0.); k = dict(bx='level', bt='turn', dc='disc', gp='level')[n]; d = D[k]; t = d['t'] if k == 'turn' else 0.; r = d['b']/1.6+.1
    b = iface.disc((3.6, 2.9), r) if k == 'disc' else poly(rect(-d['a']/2, -d['b']/2, d['a']/2, d['b']/2), 0, (3.6, 2.9 if n != 'gp' else d['b']/2+1.9), t, (0, 0))
    return scene(n, 't', W, [b], [v(*dict(bx=(1., 0., 0.), bt=(1., .6, 0.), dc=(1., .6, 0.), gp=(.3, -1., 0.))[n])], 100.)
def extra(n):
    """thin plate pushed mostly broadside; two bodies closing on each other from a gap of 1"""
    if n == 'pl': a = D['plate']['a']; return scene(n, 't', wall(rect(0, 0, 9, 6)), [poly(rect(-a/2, -.025, a/2, .025), 0, (3.6, 2.9), 0., (0, 0))], [dict(v=[.6, 1., 0.], a=[0., 0., 0.], om=0., ph=0.)], 100.)
    s = make('two', 1.); s['paths'] = [dict(v=[.2, 0., 0.], a=[0., 0., 0.], om=0., ph=0.), dict(v=[-.5, 0., .05], a=[0., 0., 0.], om=0., ph=0.)]; s['rho'] = 100.; return s
def trip(n): return carry(n) if n in ('bx', 'bt', 'dc', 'gp') else extra(n) if n in ('pl', 'tw') else march(n)
def offs(h, m=6):
    """m lattice corners spread over one cell (a seeded shift of a low-discrepancy set)"""
    r = np.random.default_rng([SEED, 77]).uniform(0, 1, 2); return [((r+k*np.array([.7548776662, .5698402910])) % 1)*h for k in range(m)]
def points(sc, n=400):
    """n points in the fluid, for the flow error"""
    X = np.random.default_rng([SEED, 78]).uniform((0, 0), (9, 6), (4*n, 2)); b = iface.placed(sc, np.zeros((iface.nbody(sc), 3))); return X[iface.solid_at(b, X) < 0][:n]
if __name__ == '__main__':
    print('lattice corner', OFF); print(*D.items(), sep='\n')
    for i in range(12): print(i, pose(i)[2])
    for k in D:
        for g in (.35, 2.2): s = make(k, g); print(k, g, iface.check(s))
    for n in ('bx', 'bt', 'dc', 'gp'): print(n, iface.check(carry(n), (0., .5, 1.)))
    for n in ('fall', 'level', 'free', 'two'): s = march(n); print(n, iface.check(s, (0., 2.) if n != 'free' else (0.,)))
