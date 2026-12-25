"""python conv.py OUT kind:where l,.. 1/H,..: power and pressure difference across the gap against the lattice, sparse direct solve in doubles"""
import json, sys, time
import numpy as np
import bf
from t2d import pose, loadfield


def one(kind, wh, l, k, form):
    b, regs, line, gaps = pose(kind, l, wh)
    M = bf.Mesh(8 * k, 8 * k, (), 1.0 / k)
    p = bf.Pose(M, b, 1.0 / k, {'none': 'none', 'bw': 'BW'}[form]); S = bf.Sys(p, bf.Quad(8), {}, load=loadfield)
    x = np.array([(M.i0[n] + M.m[n]) * M.q for n in range(M.nl)]); a = np.where(p.wet, S.area, 0)
    ax, v = line; g = np.zeros(3 * M.nl); up, dn = np.where(x[:, ax] > v + 1, a, 0), np.where(x[:, ax] < v - 1, a, 0)
    g[::3] = up / up.sum() - dn / dn.sum()
    # pressure averaged over a fixed strip on each side
    P = lambda lam: float((lam[::3] * np.where(x[:, ax] > v + 2, a, 0)).sum() / np.where(x[:, ax] > v + 2, a, 0).sum() - (lam[::3] * np.where(x[:, ax] < v - 2, a, 0)).sum() / np.where(x[:, ax] < v - 2, a, 0).sum())
    o = dict(kind=kind, where=wh, l=l, k=k, form=form, nk=0)
    for nm, F, G in (('flux', np.zeros(S.nd), g), ('load', S.F, np.zeros(3 * M.nl))):
        u, lam = S.solve(F, G); o[nm] = dict(diss=float(u @ (S.K @ u)), cross=P(lam), res=S.res)
    o['nk'] = S.nk
    return o


if __name__ == '__main__':
    c = sys.argv[2].split(':')
    with open(sys.argv[1], 'w') as f:
        for l in map(float, sys.argv[3].split(',')):
            for k in map(int, sys.argv[4].split(',')):
                for fm in ('none', 'bw'):
                    try:
                        o = one(c[0], c[1], l, k, fm)
                    except Exception as ex:
                        o = dict(kind=c[0], where=c[1], l=l, k=k, form=fm, error=repr(ex)[:200])
                    f.write(json.dumps(o) + '\n'); f.flush(); print(json.dumps(o), flush=True)
