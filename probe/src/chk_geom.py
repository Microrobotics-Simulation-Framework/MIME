"""python chk_geom.py KIND SEEDS OUT [plant]: every leaf of the rig closes; total volume; the planted missing face."""
import itertools, json, math, sys, time
import numpy as np
from geom import *
from cases import scene


def one(kind, seed, gap=0.03, plant=0, L=3, m=3.0):
    r, _ = scene(kind, gap, seed, L=L, m=m)
    t = time.time()
    V, wa, wm, pts, found, tried, leaves = 0.0, 0.0, 0.0, 0, 0, 0, 0
    tw = 0.0
    WN = np.zeros(3)
    rng = np.random.default_rng(seed)
    worst = None
    for k in range(r.L + 1):
        h = r.hk(k)
        for J in itertools.product(range(r.n[k]), repeat=3):
            I = tuple(int(r.o[k][d]) + J[d] for d in range(3))
            if r.refined(k, I):
                continue
            x0 = r.org + h * np.array(I)
            q = r.vol_quad(x0, h)
            if q is None:
                continue
            leaves += 1
            side = {}
            for d in range(3):
                for s in (0, 1):
                    y = x0.copy()
                    y[d] += s * h
                    nb = list(I)
                    nb[d] += 2 * s - 1
                    if r.in_region(k, nb) and r.refined(k, nb):
                        side[d, s] = []
                        for a_, b_ in itertools.product((0, 1), repeat=2):
                            z = y.copy()
                            z[(d + 1) % 3] += a_ * h / 2
                            z[(d + 2) % 3] += b_ * h / 2
                            side[d, s].append(r.face_quad(z, h / 2, d))
                    else:
                        side[d, s] = [r.face_quad(y, h, d)]
            ar, mo = r.closing(x0, h, q, side)
            V += q[1].sum()
            WN += q[3].sum(0)
            pts += len(q[1])
            if np.abs(ar).max() > wa:
                wa, worst = float(np.abs(ar).max()), (k, I, float(q[1].sum() / h**3))
            wm = max(wm, float(np.abs(mo).max()))
            if plant and len(q[4]):
                wet = [(sum(f[0][1].sum() for f in v) / h**2, key) for key, v in side.items()]
                wet = [w for w in wet if w[0] > 0]
                if wet:
                    a, key = wet[rng.integers(len(wet))]
                    side[key] = [[(np.zeros((0, 3)), np.zeros(0))] * (1 + r.nb)]
                    ar2, mo2 = r.closing(x0, h, q, side)
                    tried += 1
                    e = max(np.abs(ar2).max(), np.abs(mo2).max())
                    found += bool(e > 1e-10)
                    if a > 1e-9:
                        tw = max(tw, 0 if e > 1e-10 else a)
    cav = r.cavity.volume - sum(getattr(b, 'volume', math.nan) for b in r.bodies)
    rec = dict(kind=kind, seed=seed, leaves=leaves, area=wa, volume_sums=wm, worst=str(worst), volume=V, volume_error=V / cav - 1, wall_sum=float(np.abs(WN).max()),
               points=pts, planted=tried, flagged=found, largest_missed=tw, stat={k: int(v) for k, v in r.stat.items()}, seconds=time.time() - t)
    return rec


if __name__ == '__main__':
    out = []
    lo, hi = map(int, sys.argv[2].split('-'))
    for s in range(lo, hi):
        try:
            out.append(one(sys.argv[1], s, plant=len(sys.argv) > 4))
        except Exception as e:
            import traceback
            traceback.print_exc()
            out.append(dict(kind=sys.argv[1], seed=s, failed=repr(e)))
        print(out[-1], flush=True)
        json.dump(out, open(sys.argv[3], 'w'), indent=1, default=float)
