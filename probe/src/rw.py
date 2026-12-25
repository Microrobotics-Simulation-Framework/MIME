"""Volume rows of a small 2-D cut-lattice model (mf.py, copied unchanged), several statements side by side.

Velocity: (weight vanishing on solids) x Q2 on a fixed lattice, energy = squared gradients on the wet parts.
Pressure statements (argument "form:gam"):
  P      rows 1, x, y for each connected wet bit of a cell, all exact                      (control)
  M      row 1 for each bit only
  U:gam  row 1 for each bit, exact; ONE gradient (rows x, y) for each lattice cell; the tangential gradients of
         two cells that share wet face are tied with compliance gam * l * V, where over the shared wet face
         m = wh ds (wh = w / (w + h)), V = integral of (t - mean t)^2 dm, l = (int dm)^2 / int wh dm
  T:gam  the same tie, but gradients for each bit (rows x, y of a bit)
  V:gam  no exact row: constants for each bit and gradients for each cell, tied by gam * l * int [p]^2 dm
  G:gam  rows 1, x, y for each bit; both gradient components of face neighbours tied with gam * harmonic mean
         of the two second moments (isotropic comparison)
Numbers: square roots of the eigenvalues of Mp^-1/2 (B K^-1 B' + C) Mp^-1/2.
"""
import sys, json
import numpy as np
import scipy.linalg as sl
import mf
from mf import GX, GW, lag, weight

G8X, G8W = np.polynomial.legendre.leggauss(8)
G8X = (G8X + 1) / 2
G8W = G8W / 2
PLATE = [0.0, 1.0]


def geometry(kind, N, e, par=0):
    h = 1.0 / N
    if kind == 'chan':        # plate of N/2 cells with a straight slot of width e cells; side walls
        T = N // 2
        ja = (N - T) // 2
        ya, yb = ja * h, (ja + T) * h
        PLATE[0], PLATE[1] = ya, yb
        off = 0.0 if e >= 0.999 else (0.3 if par == 0 else par)
        xg = (N // 2 - 1) * h + off * h
        side = [(-1.0, h, -1.0, 2.0), (1.0 - h, 2.0, -1.0, 2.0)]
        return side + [(-1.0, xg, ya, yb), (xg + e * h, 2.0, ya, yb)]
    if kind == 'birth':       # block, one edge at a lattice line + e cells (either sign), the others by seed
        r = np.random.default_rng(int(par))
        o = r.uniform(0.15, 0.85, 3)
        i0 = int(r.integers(2, N // 2))
        side = int(r.integers(0, 4))
        lo, hi = (i0 + e) * h, (N - 2 + o[0]) * h
        a, b = (1 + o[1]) * h, (N - 2 + o[2]) * h
        return [[(lo, hi, a, b)], [(a, b, lo, hi)], [(1.0 - hi, 1.0 - lo, a, b)], [(a, b, 1.0 - hi, 1.0 - lo)]][side]
    if kind == 'corner':      # block whose corner passes a lattice vertex: two edges at lines + e cells
        r = np.random.default_rng(int(par))
        o = r.uniform(0.15, 0.85, 2)
        i0, j0 = int(r.integers(2, N // 2)), int(r.integers(2, N // 2))
        return [((i0 + e) * h, (N - 2 + o[0]) * h, (j0 + e) * h, (N - 2 + o[1]) * h)]
    if kind == 'tip':         # thin plate from the left wall; its end at a lattice line + e cells
        r = np.random.default_rng(int(par))
        i0, j0 = int(r.integers(2, N - 2)), int(r.integers(2, N - 2))
        t, oy = r.uniform(0.1, 0.5), r.uniform(0.1, 0.4)
        return [(-1.0, (i0 + e) * h, (j0 + oy) * h, (j0 + oy + t) * h)]
    if kind == 'pose':        # block at a physical place by seed (the same at every N)
        r = np.random.default_rng(int(par))
        x0, y0 = r.uniform(0.2, 0.45, 2)
        a, b = r.uniform(0.2, 0.33, 2)
        return [(x0, x0 + a, y0, y0 + b)]
    return mf.geometry(kind, N, e)


def loadf(kind):
    if kind == 'chan':
        return lambda x, y: (0.0 * x, 1.0 * ((y > PLATE[0]) & (y < PLATE[1])))
    return mf.load


def build(N, solids, load):
    """Energy root, loads, bits with their row data, wet faces between cells."""
    h = 1.0 / N
    nn = 2 * N + 1
    ns = nn * nn
    cutx = {c for s in solids for c in s[:2]}
    cuty = {c for s in solids for c in s[2:]}
    R, Rc = [], []
    fx, fy = np.zeros(ns), np.zeros(ns)
    bits = []          # dict(cell, idx, rects)
    rect_bit = {}      # (i, j, q, p) -> bit number
    grid = {}
    for j in range(N):
        for i in range(N):
            xc, yc = i * h, j * h
            bxs = sorted({xc, xc + h} | {c for c in cutx if xc < c < xc + h})
            bys = sorted({yc, yc + h} | {c for c in cuty if yc < c < yc + h})
            grid[(i, j)] = (bxs, bys)
            idx = np.array([(2 * i + a1) + nn * (2 * j + a2) for a2 in range(3) for a1 in range(3)])
            rects = {}
            for q in range(len(bxs) - 1):
                for p in range(len(bys) - 1):
                    xa, xb, ya, yb = bxs[q], bxs[q + 1], bys[p], bys[p + 1]
                    xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
                    if any(s[0] < xm < s[1] and s[2] < ym < s[3] for s in solids):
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
                    Rc.append(idx)
                    R.append(sw * py)
                    Rc.append(idx)
                    g1, g2 = load(xa + ox, ya + oy)
                    ph = w[:, None] * L
                    np.add.at(fx, idx, (wt * g1) @ ph)
                    np.add.at(fy, idx, (wt * g2) @ ph)
                    rects[(q, p)] = (xa, xb, ya, yb, ox, oy, wt, px, py)
            # connected bits of the cell's wet rectangles
            lab = {k: k for k in rects}

            def find(k):
                while lab[k] != k:
                    k = lab[k]
                return k
            for (q, p) in rects:
                for nb in ((q + 1, p), (q, p + 1)):
                    if nb in rects:
                        lab[find(nb)] = find((q, p))
            groups = {}
            for k in rects:
                groups.setdefault(find(k), []).append(k)
            for g in sorted(groups):
                for k in groups[g]:
                    rect_bit[(i, j) + k] = len(bits)
                bits.append(dict(cell=(i, j), idx=idx, rects=[rects[k] for k in groups[g]]))
    nr = sum(len(r) for r in R)
    Rg = np.zeros((nr, ns))
    k = 0
    for r, c in zip(R, Rc):
        Rg[k:k + len(r), c] = r
        k += len(r)
    act = np.where((Rg * Rg).sum(0) > 0)[0]
    # wet faces: for each pair of neighbour cells, the wet intervals with the two bits they join
    faces = []
    for (i, j), (bxs, bys) in grid.items():
        for (di, dj) in ((1, 0), (0, 1)):
            o = (i + di, j + dj)
            if o not in grid:
                continue
            obx, oby = grid[o]
            segs = []
            if di:       # face x = (i + 1) h ; intervals in y (the two cells have the same cuts in y)
                for p in range(len(bys) - 1):
                    k1, k2 = (i, j, len(bxs) - 2, p), o + (0, p)
                    if k1 in rect_bit and k2 in rect_bit:
                        segs.append((bys[p], bys[p + 1], rect_bit[k1], rect_bit[k2]))
            else:
                for q in range(len(bxs) - 1):
                    k1, k2 = (i, j, q, len(bys) - 2), o + (q, 0)
                    if k1 in rect_bit and k2 in rect_bit:
                        segs.append((bxs[q], bxs[q + 1], rect_bit[k1], rect_bit[k2]))
            if segs:
                faces.append(dict(c1=(i, j), c2=o, axis=0 if di else 1, at=((i + 1) * h if di else (j + 1) * h), segs=segs))
    return dict(N=N, h=h, nn=nn, Rg=Rg[:, act], act=act, fx=fx[act], fy=fy[act], bits=bits, faces=faces, solids=solids)


def rowdata(A, form):
    """Rows B (two components), their mass matrix, and the unknown numbering of the statement."""
    h, bits = A['h'], A['bits']
    pos = -np.ones(A['nn'] ** 2, int)
    pos[A['act']] = np.arange(len(A['act']))
    na = len(A['act'])
    cells = sorted({b['cell'] for b in bits})
    cnum = {c: k for k, c in enumerate(cells)}
    nb = len(bits)
    bycell = form in ('U', 'V')
    if form == 'M':
        ng = 0
    elif bycell:
        ng = len(cells)
    else:
        ng = nb
    n = nb + 2 * ng
    Bx, By, Mp = np.zeros((n, na)), np.zeros((n, na)), np.zeros((n, n))
    cen = {}
    for c in cells:      # centre of the cell's wet part
        ar = sx = sy = 0.0
        for b in bits:
            if b['cell'] == c:
                for (xa, xb, ya, yb, ox, oy, wt, px, py) in b['rects']:
                    ar += wt.sum()
                    sx += wt @ (xa + ox)
                    sy += wt @ (ya + oy)
        cen[c] = (sx / ar, sy / ar)
    info = []
    for k, b in enumerate(bits):
        ar = sum(r[6].sum() for r in b['rects'])
        bx_ = sum(r[6] @ (r[0] + r[4]) for r in b['rects']) / ar
        by_ = sum(r[6] @ (r[2] + r[5]) for r in b['rects']) / ar
        if bycell:
            g, (cx, cy) = cnum[b['cell']], cen[b['cell']]
        else:
            g, (cx, cy) = k, (bx_, by_)
        ok = pos[b['idx']] >= 0
        col = pos[b['idx'][ok]]
        m2 = 0.0
        for (xa, xb, ya, yb, ox, oy, wt, px, py) in b['rects']:
            ph = [np.ones_like(ox)]
            un = [k]
            if ng:
                ph += [((xa - cx) + ox) / h, ((ya - cy) + oy) / h]
                un += [nb + 2 * g, nb + 2 * g + 1]
                m2 += float(wt @ (((xa - bx_) + ox) ** 2 + ((ya - by_) + oy) ** 2))
            ph = np.stack(ph)
            un = np.array(un)
            Bx[np.ix_(un, col)] += ((ph * wt) @ px)[:, ok]
            By[np.ix_(un, col)] += ((ph * wt) @ py)[:, ok]
            Mp[np.ix_(un, un)] += (ph * wt) @ ph.T
        info.append(dict(g=g, c=(cx, cy), area=ar, m2=m2))
    return dict(Bx=Bx, By=By, Mp=Mp, nb=nb, ng=ng, info=info, cnum=cnum)


def compliance(A, D, form, gam):
    h, nb, ng, info = A['h'], D['nb'], D['ng'], D['info']
    n = nb + 2 * ng
    C = np.zeros((n, n))
    if form in ('P', 'M') or gam == 0:
        return C
    if form == 'G':
        for f in A['faces']:
            for pair in {(s[2], s[3]) for s in f['segs']}:
                m1, m2 = info[pair[0]]['m2'], info[pair[1]]['m2']
                k = gam * 2.0 * m1 * m2 / (m1 + m2) / h ** 2
                for comp in (0, 1):
                    v = np.zeros(n)
                    v[nb + 2 * pair[0] + comp] = 1.0
                    v[nb + 2 * pair[1] + comp] = -1.0
                    C += k * np.outer(v, v)
        return C
    for f in A['faces']:
        ax = f['axis']          # normal direction; the tangential gradient component is 1 - ax
        if form in ('U', 'V'):
            groups = [f['segs']]
        else:                   # T: one tie for each pair of bits
            groups = {}
            for s in f['segs']:
                groups.setdefault((s[2], s[3]), []).append(s)
            groups = list(groups.values())
        if form == 'V':         # ... but V's length is taken over the cells' whole shared face
            pass
        for segs in groups:
            ts, ms, J = [], [], []
            for (a, b, k1, k2) in segs:
                t = a + G8X * (b - a)
                if ax == 0:
                    w = weight(f['at'], 0 * t, 0.0, t, A['solids'])[0]
                    xs, ys = f['at'] + 0 * t, t
                else:
                    w = weight(0.0, t, f['at'], 0 * t, A['solids'])[0]
                    xs, ys = t, f['at'] + 0 * t
                wh = w / (w + h)
                ts.append(t)
                ms.append(G8W * (b - a) * wh)
                J.append((k1, k2, xs, ys, wh))
            t = np.concatenate(ts)
            m = np.concatenate(ms)
            whs = np.concatenate([j[4] for j in J])
            if m.sum() <= 0:
                continue
            ell = m.sum() ** 2 / (m @ whs)
            if form in ('U', 'T'):
                tb = (m @ t) / m.sum()
                Vt = m @ (t - tb) ** 2
                k1, k2 = segs[0][2], segs[0][3]
                v = np.zeros(n)
                v[nb + 2 * info[k1]['g'] + (1 - ax)] = 1.0 / h
                v[nb + 2 * info[k2]['g'] + (1 - ax)] = -1.0 / h
                C += gam * ell * Vt * np.outer(v, v)
            else:               # V: the whole jump, constants too
                rows = []
                for (k1, k2, xs, ys, wh) in J:
                    for x_, y_ in zip(xs, ys):
                        v = np.zeros(n)
                        for sgn, kk in ((1.0, k1), (-1.0, k2)):
                            v[kk] += sgn
                            v[nb + 2 * info[kk]['g']] += sgn * (x_ - info[kk]['c'][0]) / h
                            v[nb + 2 * info[kk]['g'] + 1] += sgn * (y_ - info[kk]['c'][1]) / h
                        rows.append(v)
                rows = np.array(rows)
                C += gam * ell * (rows * m[:, None]).T @ rows
    return C


def solve(kind, N, e, par, forms, want_numbers=True):
    solids = geometry(kind, N, e, par)
    A = build(N, solids, loadf(kind))
    Rg = A['Rg']
    na = Rg.shape[1]
    d = np.sqrt((Rg * Rg).sum(0))
    T = np.linalg.qr(Rg / d, mode='r')
    u0x = sl.solve_triangular(T, sl.solve_triangular(T, A['fx'] / d, trans='T')) / d
    u0y = sl.solve_triangular(T, sl.solve_triangular(T, A['fy'] / d, trans='T')) / d
    out = []
    cache = {}
    for fm in forms:
        form, gam = (fm.split(':') + ['0'])[:2]
        gam = float(gam)
        key = 'c' if form in ('U', 'V') else form if form == 'M' else 'b'
        if key not in cache:
            D = rowdata(A, form)
            X = sl.solve_triangular(T, (D['Bx'] / d).T, trans='T').T
            Y = sl.solve_triangular(T, (D['By'] / d).T, trans='T').T
            cache[key] = (D, X, Y, X @ X.T + Y @ Y.T)
        D, X, Y, S = cache[key]
        C = compliance(A, D, form, gam)
        rhs = D['Bx'] @ u0x + D['By'] @ u0y
        SC = S + C
        sc = np.sqrt(np.diag(SC))
        sc[sc == 0] = 1.0
        p = np.linalg.lstsq(SC / np.outer(sc, sc), rhs / sc, rcond=1e-15)[0] / sc
        ux = u0x - sl.solve_triangular(T, X.T @ p) / d
        uy = u0y - sl.solve_triangular(T, Y.T @ p) / d
        resx = D['Bx'] @ ux + D['By'] @ uy
        scale = np.abs(D['Bx']).sum(1) * np.abs(ux).max() + np.abs(D['By']).sum(1) * np.abs(uy).max() + 1e-300
        nb = D['nb']
        o = dict(kind=kind, N=N, e=e, par=par, form=form, gam=gam, bits=nb, grads=D['ng'], n=2 * na,
                 E=float(A['fx'] @ ux + A['fy'] @ uy), mean_res=float(np.abs(resx[:nb] / scale[:nb]).max()),
                 mean_abs=float(np.abs(resx[:nb]).max()),
                 mom_res=float(np.abs(resx[nb:] / scale[nb:]).max()) if D['ng'] else 0.0,
                 pmax=float(np.abs(p).max()))
        if kind == 'chan':
            o['flux'] = slotflux(A, N, e, par, uy)
        if want_numbers:
            dm = np.sqrt(np.diag(D['Mp']))
            Li = np.linalg.inv(np.linalg.cholesky(D['Mp'] / np.outer(dm, dm))) / dm
            St = Li @ SC @ Li.T
            sg = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (St + St.T)), 0.0))
            o['low'] = [float(v) for v in sg[:12]]
            o['median'] = float(np.median(sg))
            o['top'] = float(sg[-1])
            # the same, in units of each cell's own block (its constants and gradient): near-dependence between cells
            n = SC.shape[0]
            blk = {}
            for k, inf in enumerate(D['info']):
                c = A['bits'][k]['cell']
                blk.setdefault(c, set()).add(k)
                if D['ng']:
                    blk[c].update((D['nb'] + 2 * inf['g'], D['nb'] + 2 * inf['g'] + 1))
            Lb = np.zeros((n, n))
            for c, un in blk.items():
                un = np.array(sorted(un))
                Sb = SC[np.ix_(un, un)]
                ds = np.sqrt(np.diag(Sb))
                Lb[np.ix_(un, un)] = np.linalg.pinv(np.linalg.cholesky(Sb / np.outer(ds, ds) + 1e-14 * np.eye(len(un)))) / ds
            Sq = Lb @ SC @ Lb.T
            eq = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (Sq + Sq.T)), 0.0))
            o['eq'] = [float(v) for v in eq[:12]]
            o['eqmed'] = float(np.median(eq))
        out.append(o)
    return out


def slotflux(A, N, e, par, uy):
    """Flux of the second component through the slot on the lattice line in the middle of the plate."""
    h = 1.0 / N
    sol = A['solids']
    yl = (N // 2) * h
    xa, xb = sol[2][1], sol[3][0]
    ic = N // 2 - 1
    ox = G8X * (xb - xa)
    w = weight(xa, ox, yl, 0 * ox, sol)[0]
    nn = A['nn']
    pos = -np.ones(nn * nn, int)
    pos[A['act']] = np.arange(len(A['act']))
    tot = 0.0
    for cell in range(ic, min(ic + 2, N)):      # the slot may reach into the next column
        lx = lag(((xa - cell * h) + ox) / h)[0]
        inside = ((xa + ox) >= cell * h) & ((xa + ox) < (cell + 1) * h)
        val = (G8W * (xb - xa) * w * inside) @ lx
        idx = [(2 * cell + a1) + nn * (2 * (N // 2)) for a1 in range(3)]
        tot += sum(val[k] * uy[pos[idx[k]]] for k in range(3) if pos[idx[k]] >= 0)
    return float(tot)


if __name__ == '__main__':
    # rw.py num  kind N par forms es out      : numbers and functional at each e
    # rw.py step kind N a-b forms s out       : functional at e = -3s, -s, s, 3s for seeds a..b-1
    mode, kind, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    forms = sys.argv[5].split(',')
    fo = open(sys.argv[7], 'a')
    if mode == 'num':
        for e in [float(v) for v in sys.argv[6].split(',')]:
            for o in solve(kind, N, e, float(sys.argv[4]), forms):
                print(json.dumps(o), file=fo, flush=True)
    elif mode == 'fun':     # functional only, seeds a-b, e fixed
        a, b = [int(v) for v in sys.argv[4].split('-')]
        for sd in range(a, b):
            for o in solve(kind, N, float(sys.argv[6]), sd, forms, want_numbers=False):
                print(json.dumps(o), file=fo, flush=True)
    else:
        a, b = [int(v) for v in sys.argv[4].split('-')]
        s = float(sys.argv[6])
        for sd in range(a, b):
            res = [solve(kind, N, e, sd, forms, want_numbers=False) for e in (-3 * s, -s, s, 3 * s)]
            for k, fm in enumerate(forms):
                E = [r[k]['E'] for r in res]
                jump = (E[2] - E[1]) - 0.5 * ((E[3] - E[2]) + (E[1] - E[0]))
                print(json.dumps(dict(kind=kind, N=N, seed=sd, form=fm, s=s, E=E, step=abs(jump) / abs(E[1]),
                                      bits=[r[k]['bits'] for r in res], mean_abs=max(r[k]['mean_abs'] for r in res))),
                      file=fo, flush=True)
