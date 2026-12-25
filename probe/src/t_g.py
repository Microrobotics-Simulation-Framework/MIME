"""t_g.py H NPOS NS SEED: forms L, K, R against A on a disc of radius 2.5 that moved by `travel` cells of size H; NPOS random positions.
Per travel and order n: largest over positions of (difference / norm of the reference rows) for the weighted rows of all cut cells and for the lift rows:
A against A at order 20; then L, K, R against A at the SAME order."""
import sys, numpy as np, cut2 as C
h = float(sys.argv[1]); npos = int(sys.argv[2]); NS = [int(x) for x in sys.argv[3].split(',')]; seed = int(sys.argv[4])
print('h', h, 'positions', npos, 'seed', seed, flush=True)
for trav in (.4, .2, .1, .05, .025):
    acc = {}
    for r in range(npos):
        rng = np.random.default_rng(100 * seed + r); c0 = rng.uniform(0, h, 2); a = rng.uniform(0, 2 * np.pi); c1 = c0 + trav * h * np.array([np.cos(a), np.sin(a)])
        s = C.Case(2.5, c0, c1, h); Wref, Lref = s.load('A', 20); nw, nl = np.linalg.norm(Wref), np.linalg.norm(Lref)
        for n in NS:
            WA, LA = s.load('A', n); acc.setdefault(('A', n), []).append((np.linalg.norm(WA - Wref) / nw, np.linalg.norm(LA - Lref) / nl))
            for form in 'LKR':
                W, L = s.load(form, n); acc.setdefault((form, n), []).append((np.linalg.norm(W - WA) / nw, np.linalg.norm(L - LA) / nl))
    for n in NS:
        print('travel %.3f n %2d | ' % (trav, n) + ' | '.join('%s weighted %.1e lift %.1e' % (f, *np.max(acc[f, n], 0)) for f in 'ALKR'), flush=True)
