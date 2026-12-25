"""an aligned box moves one cell of the coarse lattice across a birth; the same motion on lattices 1, 2, (3), 4 times finer; same time steps.
wob.py SEED RE FORM M,M,.. out.json   (M = refinement)"""
from mot import *
if __name__ == '__main__':
    seed, Re, fm, ms, out = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], [int(m) for m in sys.argv[4].split(',')], sys.argv[5]
    nst = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    rng = np.random.default_rng([seed, 5]); c = rng.uniform(3.3, 4.2, 2); r = rng.uniform(.8, 1.5, 2); res = {}
    # trailing side leaves its line at s = .5
    c[0] = np.ceil(c[0] - r[0]) + r[0] - .5
    xs = (np.arange(-nst // 4, nst) + .5) / nst; t0 = time.time()
    for m in ms:
        f = lambda s, m=m: [box(m * (c[0] + s), m * c[1], m * r[0], m * r[1], 0., (1, 0, 0))]
        g = lambda y, m=m: f(y / m)
        res[m] = march(8 * m, g, xs * m, fm, Re / m); json.dump(dict(seed=seed, Re=Re, form=fm, c=c.tolist(), r=r.tolist(), xs=xs.tolist(), F=res), open(out, 'w'))
        print(m, round(time.time() - t0), flush=True)
