# Arms over lattice origins for the 2-D multilevel model dv.py. For every level: thinnest wet strip between a wall and a cell line.
import numpy as np, scipy.sparse as sp, json, sys, time, argparse
from collections import defaultdict
import dv

THIRD = 1.0 / 3.0


def strips(mesh, geo):
    """per level mesh: thinnest strip wall-to-line (ratio to its cell) among merged-size cells, and thinnest wall-to-wall part"""
    best = 1.0; film = 1.0; n = 0
    for c in mesh.cells:
        if c[0] != mesh.K:
            continue
        x0, y0, h = dv.cellgeom(c)
        for axis in (0, 1):
            a0, b0 = (y0, x0) if axis == 1 else (x0, y0)
            brs, brt = (geo.ybr, geo.xbr) if axis == 1 else (geo.xbr, geo.ybr)
            sg = dv.segs(a0, a0 + h, brs)
            if len(sg) == 1:
                continue
            for (t0, t1) in dv.segs(b0, b0 + h, brt):
                tm = 0.5 * (t0 + t1)
                wet = [bool(geo.wet(np.array(tm), np.array((p + q) / 2)) if axis == 1 else geo.wet(np.array((p + q) / 2), np.array(tm))) for p, q in sg]
                k = 0
                while k < len(sg):
                    if not wet[k]:
                        k += 1; continue
                    m = k
                    while m + 1 < len(sg) and wet[m + 1]:
                        m += 1
                    wid = (sg[m][1] - sg[k][0]) / h
                    lo = k == 0; hi = m == len(sg) - 1
                    if lo != hi:
                        best = min(best, wid); n += wid < 0.25
                    elif not lo and not hi:
                        film = min(film, wid)
                    k = m + 1
    return best, film, int(n)


_merge = dv.merge


def merge_wide(lv, meshc, geo):
    """as dv.merge, but P_j = E_j - c_j with c_j the least-energy combination of ALL functions supported in the coarse cells of j's
    support that removes the within-cell part of the rows there (cell sums free)."""
    out = _merge(lv, meshc, geo)
    mf = lv['mesh']
    par = np.array([meshc.idx[dv.anc(c, meshc.K)] for c in mf.cells])
    nf = lv['K'].shape[0]
    E = lv['_E']
    R = lv['R']
    rcm = lv['rowcell']; rm = lv['rowmean']
    rows_of = defaultdict(list)
    for rw, cf in enumerate(rcm):
        rows_of[par[cf]].append(rw)
    nch = np.bincount(par, minlength=len(meshc.cells))
    merged = nch > 1
    Sf = lv['S'].tocsc(); Sr = lv['S'].tocsr()
    fs = [frozenset(par[Sf.indices[Sf.indptr[j]:Sf.indptr[j + 1]]].tolist()) for j in range(nf)]
    ch = defaultdict(list)
    for cf, e in enumerate(par):
        ch[e].append(cf)
    Par = sp.csr_matrix((np.ones(len(par)), (par, np.arange(len(par)))), shape=(len(meshc.cells), len(par)))
    Ea = abs(E); Ea.data[:] = 1.0
    supE = (Par @ lv['S'] @ Ea).tocsc()
    groups = defaultdict(list)
    for j in range(E.shape[1]):
        groups[frozenset(supE.indices[supE.indptr[j]:supE.indptr[j + 1]].tolist())].append(j)
    g0 = (lv['G'] @ E).tocsc()
    Cr = []; Cc = []; Cv = []; nsh = 0; cmax = 1.0; big = 0
    for om, js in groups.items():
        cells = sorted(om)
        if not any(merged[e] for e in cells):
            continue
        fc = [cf for e in cells for cf in ch[e]]
        cand = np.unique(np.concatenate([Sr.indices[Sr.indptr[c]:Sr.indptr[c + 1]] for c in fc]))
        C = np.array([j for j in cand if fs[j] <= om], int)
        rws = np.concatenate([np.array(rows_of[e], int) for e in cells if merged[e]])
        tms = []
        pos = {r: k for k, r in enumerate(rws)}
        for e in cells:
            if not merged[e]:
                continue
            rr = np.array(rows_of[e], int); mean = np.where(rm[rr])[0]
            for cp in dv.comps_of(lv['J'], rr[mean]):
                v = np.zeros(len(rws)); v[[pos[rr[mean[q]]] for q in cp]] = 1 / np.sqrt(len(cp)); tms.append(v)
        # rows of cells that are not merged are kept as they are: they must not be asked to vanish, nor may they enter a least squares
        ls = dv.local_solve(lv, C, rws, np.array(tms))
        nsh += ls['short']; cmax = max(cmax, ls['cond']); big = max(big, len(C))
        X = ls['T'] @ g0[rws][:, js].toarray()
        ii, jj = np.nonzero(X)
        Cr.append(C[ii]); Cc.append(np.array(js)[jj]); Cv.append(X[ii, jj])
    Cm = sp.csr_matrix((np.concatenate(Cv), (np.concatenate(Cr), np.concatenate(Cc))), shape=E.shape) if Cv else sp.csr_matrix(E.shape)
    P = (E - Cm).tocsc()
    Dc = (lv['D'] @ P).tocsc()
    Pa = abs(P); Pa.data[:] = 1.0
    Sc = (Par @ lv['S'] @ Pa).tocsc(); Sc.data[:] = 1.0
    lv['P'] = P; lv['wcond'] = cmax; lv['wshort'] = int(nsh); lv['wbig'] = big
    out.update(D=Dc, K=(Dc.T @ Dc).tocsr(), G=(R @ lv['G'] @ P).tocsr(), S=Sc)
    return out


def frac_steps(errs, tol=1e-8):
    for k in range(1, len(errs)):
        if errs[k] <= tol:
            a, b = np.log(errs[k - 1]), np.log(errs[k]); return k - 1 + (a - np.log(tol)) / (a - b)
    return None


def geo_of(kind, L, ox, oy, gap=None, gcells=2.0):
    g = gcells * dv.H0 / 2 ** L if gap is None else gap
    yw = THIRD + oy; xb = (4 * THIRD + ox, 8 * THIRD + ox)
    if kind == 'thick':
        return dv.Geo(g=g, t=1.5 - g, yw=yw, xb=xb)
    if kind == 'thin':
        return dv.Geo(g=g, t=0.1, yw=yw, xb=xb)
    if kind == 'plates2':
        return dv.Geo(g=g, t=0.1, yw=yw + 1.0, xb=xb, twoplates=True)
    if kind == 'nowall':
        return dv.Geo(wall=False, body=False, g=g, t=1.5 - g, yw=yw, xb=xb)
    raise ValueError(kind)


def one(kind, L, ox, oy, split=None, cure='none', gap=None, seed=1, gcells=2.0):
    geo = geo_of(kind, L, ox, oy, gap, gcells); mg = geo_of('thick', L, ox, oy, gap, gcells) if kind == 'nowall' else geo
    if split == 'none':
        split = None
    dv.merge = merge_wide if cure == 'wide' else _merge
    t0 = time.time()
    res, sv, out = dv.run(L, geo, mg, split, 'prod', seed)
    st = [strips(l['mesh'], geo) for l in sv.lv]
    res.update(kind=kind, ox=ox, oy=oy, split=split, cure=cure, fs=frac_steps(out['errs']), yw=geo.yw, gap=geo.g, seed=seed,
               lev=[l['Klev'] for l in sv.lv], strip=[s[0] for s in st], film=[s[1] for s in st],
               wcond=[l.get('wcond', 0) for l in sv.lv[:-1]], wshort=[l.get('wshort', 0) for l in sv.lv[:-1]], wbig=max([l.get('wbig', 0) for l in sv.lv[:-1]]),
               secs=round(time.time() - t0, 1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kinds', nargs='+', default=['thick'])
    ap.add_argument('--L', type=int, nargs='+', default=[2, 3, 4, 5, 6, 7])
    ap.add_argument('--origins', default=None)   # file: json list of [ox, oy]
    ap.add_argument('--o', type=float, nargs='+', default=None)
    ap.add_argument('--part', type=int, nargs=2, default=[0, 1])
    ap.add_argument('--splits', nargs='+', default=['none'])
    ap.add_argument('--cures', nargs='+', default=['none'])
    ap.add_argument('--gap', type=float, default=None)
    ap.add_argument('--gcells', type=float, default=2.0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.origins:
        O = json.load(open(a.origins)); O = O[a.part[0]::a.part[1]]
    else:
        O = list(zip(a.o[0::2], a.o[1::2]))
    for (ox, oy) in O:
        for kind in a.kinds:
            for L in a.L:
                for sp_ in a.splits:
                    for cu in a.cures:
                        try:
                            r = one(kind, L, ox, oy, sp_, cu, a.gap, a.seed, a.gcells)
                        except Exception as ex:
                            r = dict(kind=kind, L=L, ox=ox, oy=oy, split=sp_, cure=cu, fail=repr(ex)[:200])
                        s = json.dumps(r)
                        if a.out:
                            open(a.out, 'a').write(s + '\n')
                        print(kind, L, '%.4f %.4f' % (ox, oy), sp_, cu, r.get('steps'), r.get('fs') and round(r['fs'], 2), r.get('least') and round(r['least'], 3),
                              r.get('strip') and [round(float(np.log2(1 / q)), 1) for q in r['strip']], r.get('mcond'), r.get('wcond') and ['%.3g' % q for q in r['wcond']],
                              r.get('wbig'), r.get('nshort'), r.get('wshort'), r.get('kerM'), r.get('secs'), r.get('fail', ''), flush=True)


if __name__ == '__main__':
    main()
