"""fresh plane scenes with one soft body in a closed room 6 x 4 (drawn by the scorer): name fKIND_SEED_STIFF[_RHO]; KIND b block, r bar, w block near the floor; STIFF h hard, s softer; load and stiffness go with density, so that the motion stays alike"""
import math, numpy as np
def draw(n):
    k, seed, st = n[1:].split('_')[:3]; rho = float((n.split('_')+['100'])[3]); r = np.random.default_rng([ord(k), int(seed)]); u = lambda a, b: round(float(r.uniform(a, b)), 3); sg = lambda: float(r.choice([-1, 1])); f = rho/100
    if k == 'r': lx, ly = u(2., 2.4), u(.25, .4); c = (u(2.6, 3.4), u(1.8, 2.2)); G = dict(h=30000., s=10000.)[st]; p = dict(A=sg()*u(400, 600), B=sg()*u(20, 60), q=math.pi/(lx/2))
    else:
        lx, ly = u(1.1, 1.5), u(.7, 1.); c = (u(2.4, 3.), u(1.9, 2.1)); G = dict(h=3000., s=1000.)[st]; p = dict(A=u(180, 260), S=sg()*u(230, 400), B=sg()*u(20, 50), D=sg()*u(40, 80))
        if c[0] > 2.7: p['A'] *= -1                                            # towards the farther side
        if k == 'w': c = (c[0], round(ly/2+u(.15, .4), 3)); p['B'] = -abs(p['B'])/2
    return dict(c=c, lx=lx, ly=ly, G=G*f, rho=rho, bar=k == 'r', p={a: (b if a == 'q' else b*f) for a, b in p.items()})
def force(d, X, t):
    """per area at the body's own points X (from its centre)"""
    g = math.sin(math.pi*t/.6)**2 if 0 < t < .6 else 0.; p = d['p']
    return g*(np.stack([0*X[..., 0], p['B']-p['A']*np.cos(p['q']*X[..., 0])], -1) if d['bar'] else np.stack([p['A']+p['S']*X[..., 1], p['B']+p['D']*X[..., 0]], -1))
if __name__ == '__main__':
    import sys
    for n in sys.argv[1:]: d = draw(n); print(n, d, 'gap below %.3f above %.3f' % (d['c'][1]-d['ly']/2, 4-d['c'][1]-d['ly']/2))
