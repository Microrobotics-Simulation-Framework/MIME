"""one arm: case, gap, cells a unit, shifts, arms, seeds; writes out/<tag>.json"""
import sys, json, math, os, time
import numpy as np
import fx

SH = [(0.37, 0.21), (0.11, 0.73), (0.64, 0.48)]


def case(name, g, seed=0):
    R = 2.0
    if name == 'c1':
        return [(0.0, R + g, R)], (-4.0, 4.0, 5.5)
    if name == 'c2':
        return [(-(R + g / 2), R + g, R), (R + g / 2, R + g, R)], (-6.5, 6.5, 5.5)
    if name == 'u2':      # two unequal discs, all gaps g
        a, b = 2.0, 1.2
        dx = math.sqrt((a + b + g) ** 2 - (a - b) ** 2)
        return [(-1.6, a + g, a), (-1.6 + dx, b + g, b)], (-5.5, 5.0, 5.5)
    if name == 'c3':
        hy = math.sqrt((2 * R + g) ** 2 - (R + g / 2) ** 2)
        return [(-(R + g / 2), R + g, R), (R + g / 2, R + g, R), (0.0, R + g + hy, R)], (-6.5, 6.5, 9.5)
    if name == 'cor':     # a disc in the corner of the floor and a nearly flat second wall (fixed)
        B = 60.0
        return [(0.0, R + g, R), (-(R + B + g), R + g, B)], (-(R + g) - 0.08, 5.0, 5.5)
    if name == 'big':     # a nearly flat face: radius 20, only the film and its mouth
        return [(0.0, 20.0 + g, 20.0)], (-8.0, 8.0, 3.0)
    if name == 'm2':      # small discs: the pocket is far smaller than a cell of side 1
        r = 0.5
        return [(-(r + g / 2), r + g, r), (r + g / 2, r + g, r)], (-3.0, 3.0, 3.0)
    if name == 'rnd':     # three discs: two on the floor side by side, one in the notch, all radii and gaps drawn
        rng = np.random.default_rng(31000 + seed)
        a, b, c = rng.uniform(1.0, 2.4, 3); q = 10 ** rng.uniform(-2.5, -0.5, 5); t = rng.uniform(-0.5, 0.5)
        A = np.array([-a + t, a + q[0]]); dy = (b + q[1]) - A[1]; B = np.array([A[0] + math.sqrt((a + b + q[2]) ** 2 - dy ** 2), b + q[1]])
        r1 = a + c + q[3]; r2 = b + c + q[4]; v = B - A; L = math.hypot(*v); p = (L * L + r1 * r1 - r2 * r2) / (2 * L)
        hh = math.sqrt(max(r1 * r1 - p * p, 0)); C = A + v / L * p + hh * np.array([-v[1], v[0]]) / L
        if C[1] - c < 0.3:
            return [(*A, a), (*B, b)], (-7.0, 7.0, 9.5)
        return [(*A, a), (*B, b), (*C, c)], (-7.0, 7.0, 10.5)
    if name == 'ord':
        rng = np.random.default_rng(7000 + seed); nb = 1 + seed % 2
        while True:
            D = [(rng.uniform(-2.5, 2.5), 0, rng.uniform(1.0, 2.2)) for _ in range(nb)]
            D = [(x, r + rng.uniform(0.5, 3.0), r) for x, _, r in D]
            if nb == 1 or 0.5 < math.hypot(D[0][0] - D[1][0], D[0][1] - D[1][1]) - D[0][2] - D[1][2] < 3:
                return D, (-6.0, 6.0, 8.5)
    raise ValueError(name)


def main():
    name = sys.argv[1]; g = float(sys.argv[2]); n = int(sys.argv[3]); nsh = int(sys.argv[4]); arms = sys.argv[5].split(',')
    seeds = [int(q) for q in sys.argv[6].split(',')] if len(sys.argv) > 6 else [0]
    os.makedirs('out', exist_ok=True); out = []
    kinds = ''.join(sorted({a[1] for a in arms if a != 'S'})); ms = sorted({int(a[2:].split('*')[0]) for a in arms if len(a) > 2})
    for seed in seeds:
        discs, box = case(name, g, seed)
        for k in range(nsh):
            sx, sy = SH[k] if name not in ('ord', 'rnd') else np.random.default_rng(9000 + seed + 100 * k).uniform(0, 1, 2)
            t0 = time.time()
            asm = fx.assemble(discs, box, 1.0 / n, sx / n, sy / n, kinds, ms, 'S' in arms)
            fixed = (1,) if name == 'cor' else ()
            rec = dict(case=name, g=g, n=n, shift=k, seed=seed, npts=asm['npts'], bits=asm['bits'], arms={}); ta = time.time() - t0
            for a in arms:
                rec['arms'][a] = fx.solve(asm, a, fixed)
            rec['sec'] = time.time() - t0; out.append(rec)
            print(name, g, n, k, seed, asm['npts'], asm['bits'], '%.0f %.0fs' % (ta, rec['sec']), flush=True)
            for a in arms:
                q = rec['arms'][a]; print('  %-7s %s net %.1e lam %.1e res %.0e' % (a, ' '.join('%.6g' % v for v in np.diag(np.array(q['R']))), q.get('net', 0), q.get('lam', 0), q['resid']))
    json.dump(out, open('out/%s_g%s_n%d_%s.json' % (name, sys.argv[2], n, seeds[0]), 'w'))


if __name__ == "__main__":
    main()
