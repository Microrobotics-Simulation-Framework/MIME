"""Does the answer jump? One block near the floor, slid over a lattice cell or turned past level, always the same n.
python smooth.py slide|turn AL N FROM TO COUNT      even places
python smooth.py edge slide|turn AL N FROM TO COUNT WANT   finds places where the number of points steps (by halving, layout only), solves on both sides of each
python smooth.py level AL N                          exactly level against a hair off level"""
import sys, os, json, numpy as np, lay, scene3 as sc
AX = (1, 2, .5)
def scene(way, t, al):
    if way == 'slide': b = sc.box('block', 100, (3.45 + t, 2.93, .86), (1, .8, .6), sc.about(AX, .17))
    else: b = sc.box('block', 100, (3.77, 2.93, .76), (1, .8, .6), sc.about(AX, t) if t else np.eye(3).tolist())
    return sc.fin('s', [b], sc.block_loads(b), al)
def model(way, t, al): return lay.Model(scene(way, t, al), near='auto', lay=(1,), wall=False)
def points(way, t, al, n):                          # points before shares: what steps
    m = model(way, t, al); c = 0; s = []
    for own, (lo, hi, ch) in enumerate(m.layout()):
        k = np.maximum(n - (ch < .3).astype(int) - (ch < .06), m.least); k = m.enough(k, n, own); s += [len(lo), int(k.prod(1).sum())]
    return s
def solve(way, t, al, n, tag):
    m = model(way, t, al); m.build(n, n); m.solve(); r = m.reading(n + 1, n + 1); d = np.sqrt(np.diag(m.C)); row = dict(tag=tag, way=way, t=t, al=al, n=n, points=m.npt, word=float(np.abs(r['one']).max()), C=m.C.tolist()); os.makedirs('out', exist_ok=True); open('out/smooth_%s.jsonl' % tag, 'a').write(json.dumps(row) + '\n'); print(tag, t, m.npt, 'word %.3f' % row['word'], np.diag(m.C), flush=True); return m.C
def off(A, B): d = np.sqrt(np.diag(B)); return 100 * np.abs((A - B) / d / d[:, None]).max()
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] in ('slide', 'turn'):
        w, al, n, lo, hi, c = a[0], float(a[1]), int(a[2]), float(a[3]), float(a[4]), int(a[5])
        for t in np.linspace(lo, hi, c): solve(w, float(t), al, n, '%s_%g_%d_%g' % (w, al, n, lo))
    elif a[0] == 'edge':
        w, al, n, lo, hi, c, k = a[1], float(a[2]), int(a[3]), float(a[4]), float(a[5]), int(a[6]), int(a[7]); T = np.linspace(lo, hi, c); P = [points(w, t, al, n) for t in T]; J = [i for i in range(c - 1) if P[i] != P[i + 1]]; print('steps between places', len(J), 'of', c - 1, flush=True)
        for i in np.array(J)[np.linspace(0, len(J) - 1, min(k, len(J))).astype(int)] if J else []:
            x, y, p = T[i], T[i + 1], P[i]
            while y - x > 1e-9: m = (x + y) / 2; q = points(w, m, al, n); x, y = (m, y) if q == p else (x, m)
            A, B = solve(w, x, al, n, 'edge_%s_%g_%d' % (w, al, n)), solve(w, y, al, n, 'edge_%s_%g_%d' % (w, al, n)); print('EDGE', w, x, y - x, p, points(w, y, al, n), 'jump %.4f %%' % off(A, B), flush=True)
    else:
        al, n = float(a[1]), int(a[2]); C0 = solve('turn', 0., al, n, 'level_%g_%d' % (al, n))
        for t in (1e-12, 1e-9, 1e-6, -1e-6, 1e-4, -1e-4): print('LEVEL', t, 'off %.4f %%' % off(solve('turn', t, al, n, 'level_%g_%d' % (al, n)), C0), flush=True)
