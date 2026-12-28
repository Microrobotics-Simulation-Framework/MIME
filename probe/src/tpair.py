"""two soft blocks turned about unlike axes, corner to face: python tpair.py GAP AL SHIFT [options of run.py]"""
import sys, numpy as np, lay, scene3 as sc
class Like:
    def __init__(s, b): s.b = b; s.c = np.array(b['c']); s.Q = np.array(b['Q']); s.h = np.array(b['half']); s.bent = False
def tilted(gap, al=0., shift=0.):
    c = np.array([3.6 + shift, 3 + shift / 2, 2.4 + shift / 3]); a = sc.box('low', 100, c, (1, .8, .5), sc.about((1, 2, 0), .3)); b = sc.box('high', 10, c + [.4, -.1, 0], (.9, .6, .4), sc.about((1, -1, 1), .5)); g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 41)] * 3, indexing='ij'), -1).reshape(-1, 3); g = g[np.abs(g).max(1) == 1]; lo, hi = c[2] + .3, c[2] + 2.5; dd = lambda: min(lay.dist(Like(a), sc.place(b, g * b['half'])).min(), lay.dist(Like(b), sc.place(a, g * a['half'])).min())
    for _ in range(40): m = (lo + hi) / 2; b['c'][2] = m; lo, hi = (lo, m) if dd() > gap else (m, hi)
    L = {f'{n}_{q["name"]}': [sc.part(q, f)] for q in (a, b) for n, f in (('x', (1, 0, 0)), ('z', (0, 0, 1)))}; L['squeeze'] = [sc.part(a, (0, 0, 1)), sc.part(b, (0, 0, -1))]; L['shear_low'] = [sc.part(a, A=sc.AS['shear_xz'])]; return sc.fin('tpair-%g-%g-%g' % (gap, al, shift), [a, b], L, al)
if __name__ == '__main__':
    S = tilted(*map(float, sys.argv[1:4])); sc.get = lambda n: S; sys.argv = ['run.py', S['name']] + sys.argv[4:]; exec(open('run.py').read())
