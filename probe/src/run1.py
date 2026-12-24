"""python run1.py CASE --h 1 --hw 1.5,.75,.375 --lw 1 --out F : first code, one converged system (its own assembly; the shared pivoted solve). NG, NQ from the environment."""
import argparse, json, time, resource, os, gc
import numpy as np, scipy.sparse as sp
import light, lf, bx, mot
from loop import Sys, Direct
from levels import Level
from cases import CASES
from exact import Exact
from post import against


def blocks(D, r):
    """dense block of each leaf (r rows a leaf) with its columns."""
    D = D.tocsr()
    cols, Ds = [], []
    for i in range(D.shape[0] // r):
        A = D[r * i:r * (i + 1)]
        c = np.unique(A.indices[A.data != 0])
        cols.append(c)
        Ds.append(A[:, c].toarray())
    return cols, Ds


def system(c, h, hws, lw, ng, nq):
    off, d = np.array(c['off']), np.array(c['d'])
    mid = off + (c['ecc'] + 3 + (4 - c['ecc']) / 2) * d
    S = light.Light(3, 7, c['ecc'], off, d, h, [(mid, w) for w in hws], [lw] * (len(hws) + 1), 100., ng=ng)
    L0 = lf.Leaf(S, d)
    L0.D = L0.Dt = L0.B = L0.Bt = L0.gather = L0.bload = None
    gc.collect()
    Lf = bx.BLeaf(S, d, L0, 'box', 'parts', 'block', ng=ng, nq=nq)
    Lf.Braw = Lf.rawB = None
    F, G, D0, net = mot.six(S, Lf)
    pj = lambda p: p - np.multiply.outer(S.one, S.one @ p)
    return S, Lf, F, G, D0, pj


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('case'), A('--h', type=float, default=1.), A('--hw', default='1.5,.75,.375'), A('--lw', type=float, default=1.), A('--out', default='out/x.json')
    a = ap.parse_args()
    t0 = time.time()
    log = lambda *q: print('[%6.1f]' % (time.time() - t0), *q, flush=True)
    c = CASES[a.case]
    hws = [float(eval(x)) for x in a.hw.split(',') if x]
    ng, nq = int(os.environ.get('NG', 4)), int(os.environ.get('NQ', 8))
    rec = dict(code=1, **vars(a), NG=ng, NQ=nq)
    S, Lf, F, G, D0, pj = system(c, a.h, hws, a.lw, ng, nq)
    nl = len(Lf.lv)
    rec.update(n=Lf.n, pieces=[int((Lf.lv == k).sum()) for k in range(S.L + 1)], regions=[(o.tolist(), int(n)) for o, n in zip(S.o, S.n)], smallest=Lf.info['smallest'],
               volume=float(Lf.vol.sum()) / (4 / 3 * np.pi * 316) - 1)
    log('assembled', rec['n'], rec['pieces'])
    D = Lf.D.tocsr()[:81 * nl]
    B = Lf.B.tocsr()
    Lf.D = Lf.Dt = Lf.B = Lf.Bt = None
    cols, Ds_ = blocks(D, 81)
    del D
    gc.collect()
    l = Level(0, list(range(nl)), cols, Ds_, None, B, None, None, [], Lf.n)
    Sy = Sys(l, pj)
    X = Direct(Sy, log)
    U, p, info = X.solve(F, G)
    rec['solve'] = dict(info, **X.info)
    X.free()
    log('solved', info)
    DU = l.Dx(U)
    E = D0 - F.T @ U - U.T @ F + DU.T @ DU
    R = D0 - F.T @ U - G.T @ p
    Ds = (E + E.T) / 2
    nD = np.linalg.norm(Ds)
    rec.update(D=Ds, asym_energy=np.linalg.norm(E - E.T) / nD, asym_react=np.linalg.norm(R - R.T) / nD, react_minus_energy=np.linalg.norm(R - Ds) / nD,
               rows=float((np.linalg.norm(pj(B @ U) - G, axis=0) / np.linalg.norm(G, axis=0)).max()), mult=np.linalg.norm(pj(p), axis=0) / np.sqrt(np.diag(Ds)))
    if c['ecc']:
        rec['err'] = against(Ds, c['d'], Exact(c['ecc']))
        log('errors', {k: float(v) for k, v in rec['err'].items() if k != 'diag'})
    rec['wall'] = time.time() - t0
    rec['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    json.dump(rec, open(a.out, 'w'), indent=0, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    log('done', rec['peak_gib'])


if __name__ == '__main__':
    main()
