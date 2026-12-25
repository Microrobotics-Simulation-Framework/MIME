"""one arm: a case at one gap and one cell size, some lattice shifts, several arms; writes out/<tag>.json"""
import sys, json, math, os, time
import numpy as np
import fm

SH = [(0.37, 0.21), (0.11, 0.73), (0.64, 0.48)]


def case(name, g, seed=0):
    R = 2.0
    if name == 'c1':
        return [(0.0, R + g, R)], (-4.0, 4.0, 5.5)
    if name == 'c2':
        return [(-(R + g / 2), R + g, R), (R + g / 2, R + g, R)], (-6.5, 6.5, 5.5)
    if name == 'c2w':
        return [(-(R + 0.75), R + g, R), (R + 0.75, R + g, R)], (-7.0, 7.0, 5.5)
    if name == 'c3':
        hy = math.sqrt((2 * R + g) ** 2 - (R + g / 2) ** 2)
        return [(-(R + g / 2), R + g, R), (R + g / 2, R + g, R), (0.0, R + g + hy, R)], (-6.5, 6.5, 9.5)
    if name == 'ord':
        rng = np.random.default_rng(1000 + seed)
        R = rng.uniform(1.5, 3.0); gg = rng.uniform(0.5, 3.0)
        return [(rng.uniform(-0.5, 0.5), R + gg, R)], (-5.0, 5.0, 2 * R + gg + 2.5)
    raise ValueError(name)


def main():
    name = sys.argv[1]; g = float(sys.argv[2]); n = int(sys.argv[3]); nsh = int(sys.argv[4]); arms = sys.argv[5].split(',')
    seeds = [int(q) for q in sys.argv[6].split(',')] if len(sys.argv) > 6 else [0]
    cond = len(sys.argv) > 7 and sys.argv[7] == 'cond'
    os.makedirs('out', exist_ok=True)
    out = []
    for seed in seeds:
        discs, box = case(name, g, seed)
        for k in range(nsh):
            sx, sy = SH[k]
            if name == 'ord':
                rng = np.random.default_rng(5000 + seed); sx, sy = rng.uniform(0, 1, 2)
            t0 = time.time()
            asm = fm.assemble(discs, box, 1.0 / n, sx / n, sy / n)
            rec = dict(case=name, g=g, n=n, shift=k, seed=seed, npts=asm['npts'], area=asm['area'],
                       gmin=float(asm['info'][:, 1].min()), arms={})
            for a in arms:
                rec['arms'][a] = fm.solve(asm, a, cond)
            rec['sec'] = time.time() - t0
            out.append(rec)
            print(name, g, n, k, seed, asm['npts'], '%.0fs' % rec['sec'],
                  ' '.join('%s %.6g' % (a, rec['arms'][a]['R'][1][1]) for a in arms), flush=True)
    tag = '%s_g%s_n%d' % (name, sys.argv[2], n) + ('_s%d' % seeds[0] if name == 'ord' else '')
    json.dump(out, open('out/%s.json' % tag, 'w'))


if __name__ == "__main__":
    main()
