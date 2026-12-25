"""Tied forms of the small 2-D cut-lattice model in mf.py (copied unchanged), side by side with the plain form.

Forms (argument "form:gam"):
  p        plain (no tie)
  a:gam    tie of fixed strength: gam * integral over both cells of (q1 - q2)^2, every face between wet cells
  c:gam    the same on faces with a cut cell only (mf.py's default)
  h:gam    strength in units of the pair's own energy: gam * hm(s1, s2) / h^2 * the same integral,
           s_i = mean own energy of the cell's nine functions, hm = harmonic mean
  m:gam    as h with the larger of s1, s2 (control for h)
  d:gam    as h, times the dry share of the two cells' area (no term between whole cells)
Geometries: mf.py's, and
  chan     plate of T cells with a straight slot of width e cells inside one column; side walls; load (0, 1)
  step     the same, slot of width e on the lower half and 3 e on the upper half
  birth    block with one edge at a lattice line + e cells (e of either sign), other edges by seed
  body     block at fixed physical coordinates (for refinement)
"""
import sys, json
import numpy as np
import scipy.linalg as sl
import mf
from mf import GX, GW, lag, weight


def geometry(kind, N, e, par=0):
    h = 1.0 / N
    if kind in ('chan', 'step'):
        T = int(par) if par else N // 2
        ja = (N - T) // 2
        ya, yb = ja * h, (ja + T) * h
        PLATE[0], PLATE[1] = ya, yb
        off = 0.0 if e >= 0.999 else 0.3
        xg = (N // 2 - 1) * h + off * h
        side = [(-1.0, h, -1.0, 2.0), (1.0 - h, 2.0, -1.0, 2.0)]
        if kind == 'chan':
            return side + [(-1.0, xg, ya, yb), (xg + e * h, 2.0, ya, yb)]
        ym = 0.5 * (ya + yb)
        return side + [(-1.0, xg, ya, yb), (xg + e * h, 2.0, ya, ym), (xg + min(3 * e, 0.65) * h, 2.0, ym, yb)]
    if kind == 'birth':
        r = np.random.default_rng(int(par))
        o = r.uniform(0.15, 0.85, 3)
        i0 = int(r.integers(2, N // 2))
        side = int(r.integers(0, 4))
        lo, hi = (i0 + e) * h, (N - 2 + o[0]) * h          # the birthing edge and its opposite
        a, b = (1 + o[1]) * h, (N - 2 + o[2]) * h
        if side == 0:
            return [(lo, hi, a, b)]
        if side == 1:
            return [(a, b, lo, hi)]
        if side == 2:
            return [(1.0 - hi, 1.0 - lo, a, b)]
        return [(a, b, 1.0 - hi, 1.0 - lo)]
    if kind == 'body':
        return [(0.3137, 0.6719, 0.2713 + e, 0.5391 + e)]
    return mf.geometry(kind, N, e)


def loadf(kind):
    if kind in ('chan', 'step'):      # unit push along the slot, inside the plate's rows only (N = 8k, plate on rows)
        return lambda x, y: (0.0 * x, 1.0 * ((y > PLATE[0]) & (y < PLATE[1])))
    return mf.load


PLATE = [0.0, 1.0]
ROWS = ['cell']


def assemble(N, solids, form, gam, load):
    h = 1.0 / N
    nn = 2 * N + 1
    ns = nn * nn
    rows, cols = [], []
    brx, bry, bcol, wet, cut, own, wetarea = [], [], [], {}, {}, {}, {}
    fx = np.zeros(ns)
    fy = np.zeros(ns)
    npts = {}
    cutx = {c for s in solids for c in s[:2]}
    cuty = {c for s in solids for c in s[2:]}
    for j in range(N):
        for i in range(N):
            xc, yc = i * h, j * h
            bxs = sorted({xc, xc + h} | {c for c in cutx if xc < c < xc + h})
            bys = sorted({yc, yc + h} | {c for c in cuty if yc < c < yc + h})
            idx = np.array([(2 * i + a1) + nn * (2 * j + a2) for a2 in range(3) for a1 in range(3)])
            R = []
            bx = np.zeros(9)
            by = np.zeros(9)
            area = 0.0
            dry = False
            for q in range(len(bxs) - 1):
                for p in range(len(bys) - 1):
                    xa, xb, ya, yb = bxs[q], bxs[q + 1], bys[p], bys[p + 1]
                    xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
                    if any(s[0] < xm < s[1] and s[2] < ym < s[3] for s in solids):
                        dry = True
                        continue
                    ox = np.repeat(GX * (xb - xa), 4)
                    oy = np.tile(GX * (yb - ya), 4)
                    wt = np.repeat(GW, 4) * np.tile(GW, 4) * (xb - xa) * (yb - ya)
                    w, wx, wy = weight(xa, ox, ya, oy, solids)
                    lx, dlx = lag(((xa - xc) + ox) / h)
                    ly, dly = lag(((ya - yc) + oy) / h)
                    L = np.einsum('pb,pa->pba', ly, lx).reshape(-1, 9)
                    Lx = np.einsum('pb,pa->pba', ly, dlx).reshape(-1, 9) / h
                    Ly = np.einsum('pb,pa->pba', dly, lx).reshape(-1, 9) / h
                    px = wx[:, None] * L + w[:, None] * Lx
                    py = wy[:, None] * L + w[:, None] * Ly
                    sw = np.sqrt(wt)[:, None]
                    R.append(sw * px)
                    R.append(sw * py)
                    bx += wt @ px
                    by += wt @ py
                    g1, g2 = load(xa + ox, ya + oy)
                    ph = w[:, None] * L
                    np.add.at(fx, idx, (wt * g1) @ ph)
                    np.add.at(fy, idx, (wt * g2) @ ph)
                    area += wt.sum()
            if area > 0:
                R = np.vstack(R)
                rows.append(R)
                cols.append(idx)
                brx.append(bx)
                bry.append(by)
                bcol.append(idx)
                wet[(i, j)] = len(rows) - 1
                cut[(i, j)] = dry
                own[(i, j)] = float((R * R).sum() / 9.0)
                wetarea[(i, j)] = min(area, h * h)
                npts[(i, j)] = len(R) // 2
    ncell = len(rows)
    nface = 0
    if form != 'p' and gam > 0:
        s4 = np.repeat(GX, 4)
        t4 = np.tile(GX, 4)
        w4 = np.repeat(GW, 4) * np.tile(GW, 4) * h * h
        for (i, j) in list(wet):
            for (di, dj) in ((1, 0), (0, 1)):
                o = (i + di, j + dj)
                if o not in wet:
                    continue
                if form == 'c' and not (cut[(i, j)] or cut[o]):
                    continue
                s1, s2 = own[(i, j)], own[o]
                if form in ('a', 'c'):
                    g = gam
                elif form == 'h':
                    g = gam * 2.0 * s1 * s2 / (s1 + s2) / (h * h)
                elif form == 'd':      # as h, times the dry share of the pair's area
                    g = gam * 2.0 * s1 * s2 / (s1 + s2) / (h * h) * (1.0 - (wetarea[(i, j)] + wetarea[o]) / (2 * h * h))
                    if g <= 0.0:
                        continue
                elif form == 'm':
                    g = gam * max(s1, s2) / (h * h)
                else:
                    raise ValueError(form)
                nface += 1
                i1 = cols[wet[(i, j)]]
                i2 = cols[wet[o]]
                for shift in (0.0, 1.0):
                    sx, sy = s4 + shift * di, t4 + shift * dj
                    l1 = np.einsum('pb,pa->pba', lag(sy)[0], lag(sx)[0]).reshape(-1, 9)
                    l2 = np.einsum('pb,pa->pba', lag(sy - dj)[0], lag(sx - di)[0]).reshape(-1, 9)
                    un = np.union1d(i1, i2)
                    M = np.zeros((16, len(un)))
                    M[:, np.searchsorted(un, i1)] += l1
                    M[:, np.searchsorted(un, i2)] -= l2
                    rows.append(np.sqrt(g * w4)[:, None] * M)
                    cols.append(un)
    nr = sum(len(r) for r in rows)
    Rg = np.zeros((nr, ns))
    k = 0
    for r, c in zip(rows, cols):
        Rg[k:k + len(r), c] = r
        k += len(r)
    nphys = sum(len(r) for r in rows[:ncell])
    diag = (Rg * Rg).sum(0)
    act = np.where(diag > 0)[0]
    Bx = np.zeros((ncell, ns))
    By = np.zeros((ncell, ns))
    for c in range(ncell):
        Bx[c, bcol[c]] = brx[c]
        By[c, bcol[c]] = bry[c]
    if ROWS[0] == 'sum':       # one row only: the sum of all cells' rows (no row is born with a cell)
        Bx = Bx.sum(0, keepdims=True)
        By = By.sum(0, keepdims=True)
    return dict(N=N, nn=nn, Rg=Rg[:, act], act=act, Bx=Bx[:, act], By=By[:, act], fx=fx[act], fy=fy[act],
                wet=wet, cut=cut, npts=npts, nface=nface, ncell=ncell, nphys=nphys)


def scaled_least(A):
    """Least over greatest singular value of the unit-scaled root, on the kernel of the rows (dense)."""
    Rg = A['Rg']
    na = Rg.shape[1]
    d = np.sqrt((Rg * Rg).sum(0))
    B = np.hstack([A['Bx'], A['By']]) / np.concatenate([d, d])
    B = B / np.linalg.norm(B, axis=1)[:, None]
    U, s, Vt = np.linalg.svd(B)
    rank = int((s > 1e-13 * s[0]).sum())
    Z = Vt[rank:].T
    RZ = np.vstack([(Rg / d) @ Z[:na], (Rg / d) @ Z[na:]])
    sv = sl.svdvals(RZ)
    return float(sv[-1] / sv[0]), float(sv[-2] / sv[0]), float(sv[-6] / sv[0])


def flux(A, kind, N, e, par, u, fr):
    """Flux of the second component through the slot on the lattice line at the fraction fr of the plate."""
    h = 1.0 / N
    T = int(par) if par else N // 2
    ja = (N - T) // 2
    jl = min(max(ja + int(round(fr * T)), ja), ja + T - 1)
    ic = N // 2 - 1
    sol = geometry(kind, N, e, par)
    yl = jl * h
    ins = [s for s in sol[2:] if s[2] - 1e-12 <= yl <= s[3] + 1e-12 and (jl * h < s[3] - 1e-12 or s[3] >= 1.0)]
    xa = max(s[1] for s in sol[2:] if s[0] < 0 and s[2] <= yl <= s[3])
    cands = [s[0] for s in sol[2:] if s[1] > 1 and s[2] <= yl + 1e-12 and yl + 1e-12 < s[3]]
    xb = min(cands)
    gx, gw = np.polynomial.legendre.leggauss(8)
    ox = (gx + 1) / 2 * (xb - xa)
    w = weight(xa, ox, yl, 0 * ox + 1e-300, sol)[0]
    lx = lag(((xa - ic * h) + ox) / h)[0]
    nn = A['nn']
    idx = np.array([(2 * ic + a1) + nn * (2 * jl) for a1 in range(3)])
    pos = -np.ones(nn * nn, int)
    pos[A['act']] = np.arange(len(A['act']))
    na = len(A['act'])
    val = (gw / 2 * (xb - xa) * w) @ lx
    return float(sum(val[k] * u[na + pos[idx[k]]] for k in range(3) if pos[idx[k]] >= 0))


def case(kind, N, e, form, gam, arms, par=0, least=True):
    A = assemble(N, geometry(kind, N, e, par), form, gam, loadf(kind))
    uref, ri = mf.reference(A)
    na = A['Rg'].shape[1]
    f = np.concatenate([A['fx'], A['fy']])
    Rp = A['Rg'][:A['nphys']]
    ephys = float(sum(((Rp @ uref[k * na:(k + 1) * na]) ** 2).sum() for k in (0, 1)))
    etot = float(sum(((A['Rg'] @ uref[k * na:(k + 1) * na]) ** 2).sum() for k in (0, 1)))
    out = dict(kind=kind, N=N, e=e, par=par, form=form, gam=gam, n=2 * na, cells=A['ncell'],
               cutcells=int(sum(A['cut'][c] for c in A['wet'])), faces=A['nface'], ref=ri,
               Eref=float(f @ uref), Ephys=ephys, Etie=etot - ephys, arms={})
    if kind in ('chan', 'step'):
        out['flux'] = [flux(A, kind, N, e, par, uref, fr) for fr in (0.25, 0.5, 0.75)]
    if least:
        out['least'] = scaled_least(A)
    if arms:
        Mc, cdiag = mf.coarse_part(A)
        out['coarse_diag'] = float(cdiag)
    for arm in arms:
        Mf, info = mf.fine_part(A, arm)
        res = mf.run(A, Mf + Mc, uref)
        res.update({k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in info.items()})
        out['arms'][arm] = res
    return out


def births(N, seeds, forms, ss, fo):
    """Energy functional at e = -3 s, -s, +s, +3 s round the birth of a row of slivers; step = second difference."""
    for sd in seeds:
        for fm in forms:
            form, gam = (fm.split(':') + ['0'])[:2]
            for s in ss:
                E = []
                for e in (-3 * s, -s, s, 3 * s):
                    A = assemble(N, geometry('birth', N, e, sd), form, float(gam), mf.load)
                    uref, ri = mf.reference(A)
                    E.append(float(np.concatenate([A['fx'], A['fy']]) @ uref))
                print(json.dumps(dict(seed=sd, form=form, gam=float(gam), s=s, E=E, n=2 * A['Rg'].shape[1],
                                      Tcond=ri['Tcond'])), file=fo, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'births1':
        ROWS[0] = 'sum'
        sys.argv[1] = 'births'
    if sys.argv[1] == 'births':
        a, b = [int(v) for v in sys.argv[3].split('-')]
        births(int(sys.argv[2]), range(a, b), sys.argv[4].split(','), [float(v) for v in sys.argv[5].split(',')],
               open(sys.argv[6], 'a'))
        sys.exit(0)
    # tie.py kind N par forms es arms out      forms like p,a:1e-3,h:1e-2 ; arms like star,diag or - for none
    kind, N, par = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    forms = sys.argv[4].split(',')
    es = [float(v) for v in sys.argv[5].split(',')]
    arms = [] if sys.argv[6] == '-' else sys.argv[6].split(',')
    fo = open(sys.argv[7], 'a') if len(sys.argv) > 7 else sys.stdout
    for e in es:
        for fm in forms:
            form, gam = (fm.split(':') + ['0'])[:2]
            o = case(kind, N, e, form, float(gam), arms, par, least=(N <= 8))
            print(json.dumps(o), file=fo, flush=True)
