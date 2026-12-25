"""closure of 3-D cut cells: the one-body boundary (c3) beside the line rules of the second 3-D code (geom, unchanged).
usage: run3.py family seed count out.json"""
import sys, json
import numpy as np
from c3 import Cell
from geom import Rig, Body, Ellipsoid


def scene(fam, rng):
    e = rng.normal(size=3)
    e /= np.linalg.norm(e)
    if fam in ('body', 'cav'):
        R = np.exp(rng.uniform(np.log(0.9), np.log(8)))
        return rng.uniform(0, 1, 3) - R * e, R, (1 if fam == 'body' else -1), None
    k = rng.integers(1, 13)
    dl = 10.0**(-k) * rng.uniform(1, 9.99)
    e = np.abs(e) + 0.15
    e /= np.linalg.norm(e)
    R = rng.uniform(2, 6)
    if fam == 'tipc':
        return -(R - dl) * e, R, -1, dl
    return (R + dl) * e, R, 1, dl


def lines(c, R, sg, order, n, lo, L, area, tgts):
    """the second code's rule on the same cell: its own closure (over the piece's area), volume, and the multiplier that
    would make its points carry the boundary's volume and first moments."""
    far = Ellipsoid(np.zeros(3), 1e3)
    if sg > 0:
        r = Rig([Body([Ellipsoid(c, R)])], far, np.zeros(3), order=order)
        idx = [0]
    else:
        r = Rig([Body([Ellipsoid(np.array([500.0, 0, 0]), 1.0)])], Ellipsoid(c, R), np.zeros(3), order=order)
        idx = [1]
    x0, h = np.zeros(3), 1.0
    k = r.axis(x0, h, idx)[0]
    if order:
        cut = r.cut_box(x0, h, k, order, idx, flat=False)
        side = None
    else:
        cut = r.cut_box(x0, h, k, n, idx, flat=True)
        side = {}
        for d in range(3):
            for s in (0, 1):
                y = x0.copy()
                y[d] += s * h
                side[d, s] = [r.face_rule(y, h, d, 2 * n, idx, flat=True)]
    P, W = cut[0], cut[1]
    if len(W) == 0:
        return None
    ar, mo = r.closing(x0, h, cut, side)
    ph = np.concatenate([np.ones((len(P), 1)), (P - lo) / L], 1)
    G = (ph * W[:, None]).T @ ph
    fit = []
    for tgt in tgts:
        try:
            f = ph @ np.linalg.solve(G, tgt)
            fit.append([float(np.abs(f - 1).max()), float(f.min())])
        except np.linalg.LinAlgError:
            fit.append(None)
    return dict(cl=float(max(np.abs(ar).max(), np.abs(mo).max()) / area), vol=float(W.sum()), npts=len(W), wmin=float(W.min()), fit=fit)


def main(fam, seed, count, out):
    rng = np.random.default_rng(seed)
    rec = []
    for it in range(count):
        c, R, sg, dl = scene(fam, rng)
        row = dict(it=it, dl=dl, R=R)
        try:
            q = {d: Cell(c, R, sg, d=d).numbers() for d in (4, 8, 12)}
        except Exception as ex:
            row['err'] = str(ex)[:80]
            rec.append(row)
            continue
        if q[8] is None or q[8]['narc'] == 0:
            row['skip'] = True
            rec.append(row)
            continue
        row['one'] = {d: (q[d]['cl'], q[d]['V'], q[d]['L'], q[d]['area'], q[d]['wall'], q[d]['apex_in'], q[d]['narc']) for d in q}
        L = q[8]['L']
        v = rng.normal(size=3)
        v *= 1e-6 * L / np.linalg.norm(v)
        pf = Cell(c, R, sg, d=12, shift=('fan', int(rng.integers(1 << 20)), int(rng.integers(1 << 20)), v)).numbers()
        row['plant_fan'] = pf['cl']
        row['plant_arc'] = Cell(c, R, sg, d=8, shift=('arc', int(rng.integers(1 << 20)), int(rng.integers(1 << 20)), v[:2])).numbers()['cl']
        lo = np.array(q[12]['lo'])
        tg = lambda z: np.concatenate([[z['V']], np.array(z['mom']) / z['L']])
        tgt = [tg(q[12]), tg(pf), tg(q[8]), tg(q[4])]              # the body, the body with one wall number moved, the coarser bodies
        row['lines'] = {}
        for name, order, n in (('A4', 4, None), ('B6', None, 6), ('B10', None, 10), ('B16', None, 16)):
            try:
                row['lines'][name] = lines(c, R, sg, order, n, lo, q[12]['L'], q[12]['area'], tgt)
            except Exception as ex:
                row['lines'][name] = dict(err=str(ex)[:80])
        rec.append(row)
    json.dump(dict(fam=fam, seed=seed, rec=rec), open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
