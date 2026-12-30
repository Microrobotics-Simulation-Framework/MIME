"""how many functions live in a coat of W cells round the box and round the walls, against no depth; test room and a room twice as wide"""
import sys; sys.path.insert(0,'r8tst'); import form3 as f3, numpy as np; from scene3 import Scene3
def alive(F, b, W):
    c, l, mp = b.lat[0]; g = np.stack([v.ravel() for v in np.meshgrid(*[np.arange(.05, L, .1*F.h*1.0) for L in F.S.room], indexing='ij')], 1); d = b.dist(g); g = g[(d < W) & (F.S.where(g) == -1)]; m = np.zeros(b.np, bool)
    for q in np.array_split(np.arange(len(g)), len(g)//100000+1): i = b.ids(g[q])[0]; m[i[i >= 0]] = True
    return int(m.sum())
for n in ('box3', 'box3-100'):
    for wide in (1, 2):
        for c in (1., 2/3):
            S = Scene3('r8tst/scenes3/%s.json' % n); sh = np.array(S.room)*(wide-1)/2; S.room = S.room*wide; S.bodies[0].c = S.bodies[0].c+sh; F = f3.Form(S, c); G = f3.Form(S, c, walls=1); b, w = G.b; nf = len(F.lays)+1; k = 3*nf; a0, a1, a2 = alive(F, F.b[0], 1e9), alive(G, b, 2*c), alive(G, w, 2*c); print(n, 'room x%d' % wide, 'cell %.2f' % c, 'families %d' % nf, '| no depth: body %d + gradients %d + room %d = %d' % (k*a0, a0, 3*F.nr, (k+1)*a0+3*F.nr), '| 2 cells + wall bodies: body %d + gradients %d + walls %d + room %d = %d' % (k*a1, a1, k*a2, 3*F.nr, (k+1)*a1+k*a2+3*F.nr), flush=True)
