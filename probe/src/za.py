"""2-D steady Stokes on a cut lattice: Q2 lattice functions times a wall weight,
lift by shares, axis-aligned rectangular bodies in a closed box, exact tensor
Gauss quadrature split at every lattice line and body edge.
Volume rows of four kinds:
  PL  1, x, y on each cell's fluid (one set a cell)
  PB  1, x, y on each connected bit of a cell's fluid
  V   one bilinear hat a lattice vertex, cut to the fluid
  VC  one hat a vertex and connected part of (its support meets the fluid)
  VS  one hat a vertex, and the same hat times psi; the velocity has the lattice functions times psi as well.
      psi = the angle under which the mid-line of a thin body is seen (smooth in the fluid, jumps across the body)
Energy form: grad u : grad u, viscosity 1.
"""
import sys, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as la
from scipy.ndimage import label

EPS = 1e-30


def cabs(z):
    return z * np.sign(z.real)


class Geo:
    def __init__(self, nx, ny, h, bodies, q=4, sub=1):
        self.nx, self.ny, self.h = nx, ny, h
        self.Lx, self.Ly = nx * h, ny * h
        self.bodies = [tuple(map(float, b)) for b in bodies]
        self.q, self.sub = q, sub

    def walls(self, x, y):
        ws = [x, self.Lx - x, y, self.Ly - y]
        for (a, b, c, d) in self.bodies:
            f1 = 0.5 * (b - a) - cabs(x - 0.5 * (a + b))
            f2 = 0.5 * (d - c) - cabs(y - 0.5 * (c + d))
            ws.append(np.sqrt(f1 * f1 + f2 * f2) - f1 - f2)
        return ws

    def WS(self, x, y):
        ws = self.walls(x, y)
        inv = sum(1.0 / w for w in ws)
        W = 1.0 / inv
        sig = [(1.0 / ws[4 + k]) / inv for k in range(len(self.bodies))]
        return W, sig

    def fields(self, X, Y):
        W, sig = self.WS(X, Y)
        Wx, sx = self.WS(X + 1j * EPS, Y)
        Wy, sy = self.WS(X, Y + 1j * EPS)
        return (W.real, Wx.imag / EPS, Wy.imag / EPS,
                [s.real for s in sig], [s.imag / EPS for s in sx], [s.imag / EPS for s in sy])


def breaks(n, h, edges, sub):
    pts = list(np.arange(n * sub + 1) * (h / sub))
    for e in edges:
        if 0 < e < n * h:
            pts.append(e)
    pts = np.array(sorted(pts))
    keep = np.r_[True, np.diff(pts) > 1e-15]
    return pts[keep]


def l2(xi):
    return (np.array([(1 - xi) * (1 - 2 * xi), 4 * xi * (1 - xi), xi * (2 * xi - 1)]),
            np.array([4 * xi - 3, 4 - 8 * xi, 4 * xi - 1]))


def build(geo, kinds=('PL', 'PB', 'V', 'VC'), thin=(), center=0):
    nx, ny, h, q = geo.nx, geo.ny, geo.h, geo.q
    nb = len(geo.bodies); ne = len(thin)
    xb = breaks(nx, h, [e for b in geo.bodies for e in (b[0], b[1], 0.5 * (b[0] + b[1]))], geo.sub)
    yb = breaks(ny, h, [e for b in geo.bodies for e in (b[2], b[3], 0.5 * (b[2] + b[3]))], geo.sub)
    xm, ym = 0.5 * (xb[1:] + xb[:-1]), 0.5 * (yb[1:] + yb[:-1])
    FM = np.ones((len(xm), len(ym)), bool)
    for (a, b, c, d) in geo.bodies:
        FM &= ~(((xm > a) & (xm < b))[:, None] & ((ym > c) & (ym < d))[None, :])
    cx = np.minimum((xm / h).astype(int), nx - 1)
    cy = np.minimum((ym / h).astype(int), ny - 1)
    gp, gw = np.polynomial.legendre.leggauss(q)
    gp, gw = 0.5 * (gp + 1), 0.5 * gw
    # global component labels of the fluid
    glab, ncomp = label(FM)
    # bits of each cell
    cells = {}
    for i in range(nx):
        Ix = np.where(cx == i)[0]
        for j in range(ny):
            Iy = np.where(cy == j)[0]
            sm = FM[np.ix_(Ix, Iy)]
            if not sm.any():
                continue
            lab, nbit = label(sm)
            cells[(i, j)] = (Ix, Iy, lab, nbit)
    # row numbering
    rows = {k: {} for k in kinds}   # key (i,j,bit,t) -> row
    nrow = {k: 0 for k in kinds}
    for (i, j), (Ix, Iy, lab, nbit) in cells.items():
        for t in range(3):
            if 'PL' in kinds:
                for b in range(1, nbit + 1):
                    rows['PL'][(i, j, b, t)] = nrow['PL'] + t
            if 'PB' in kinds:
                for b in range(1, nbit + 1):
                    rows['PB'][(i, j, b, t)] = nrow['PB'] + 3 * (b - 1) + t
        if 'PL' in kinds:
            nrow['PL'] += 3
        if 'PB' in kinds:
            nrow['PB'] += 3 * nbit
    vinfo = {}
    for I in range(nx + 1):
        for J in range(ny + 1):
            cl = [(i, j) for i in (I - 1, I) for j in (J - 1, J) if (i, j) in cells]
            if not cl:
                continue
            Ix = np.where((cx >= I - 1) & (cx <= I))[0]
            Iy = np.where((cy >= J - 1) & (cy <= J))[0]
            lab, nc = label(FM[np.ix_(Ix, Iy)])
            if 'V' in kinds:
                rv = nrow['V']; nrow['V'] += 1
            if 'VC' in kinds:
                r0 = nrow['VC']; nrow['VC'] += nc
            if 'VS' in kinds:
                rs_ = nrow['VS']; nrow['VS'] += 1 + ne
            vinfo[(I, J)] = nc
            for (i, j) in cl:
                cIx, cIy, clab, nbit = cells[(i, j)]
                t = (I - i) + 2 * (J - j)
                for b in range(1, nbit + 1):
                    a, c = np.argwhere(clab == b)[0]
                    comp = lab[cIx[a] - Ix[0], cIy[c] - Iy[0]]
                    if 'V' in kinds:
                        rows['V'][(i, j, b, t)] = rv
                    if 'VC' in kinds:
                        rows['VC'][(i, j, b, t)] = r0 + comp - 1
                    if 'VS' in kinds:
                        for e in range(1 + ne):
                            rows['VS'][(i, j, b, t + 4 * e)] = rs_ + e
    nn = (2 * nx + 1) * (2 * ny + 1)
    nl = 2 * nn * (1 + ne)
    nd = nl + 2 * nb          # lattice dofs x, y (then the same times psi), then lifts (body, dir)
    AI, AJ, AV = [], [], []
    BI = {k: [] for k in kinds}; BJ = {k: [] for k in kinds}; BV = {k: [] for k in kinds}
    MI = {k: [] for k in kinds}; MJ = {k: [] for k in kinds}; MV = {k: [] for k in kinds}
    bits = []     # (i,j,bit, area, global comp, cols, dvec) for diagnostics
    for (i, j), (Ix, Iy, lab, nbit) in cells.items():
        px = np.concatenate([xb[a] + gp * (xb[a + 1] - xb[a]) for a in Ix])
        wx = np.concatenate([gw * (xb[a + 1] - xb[a]) for a in Ix])
        py = np.concatenate([yb[a] + gp * (yb[a + 1] - yb[a]) for a in Iy])
        wy = np.concatenate([gw * (yb[a + 1] - yb[a]) for a in Iy])
        X, Y = np.meshgrid(px, py, indexing='ij')
        wt = wx[:, None] * wy[None, :]
        plab = np.repeat(np.repeat(lab, q, 0), q, 1)
        fl = plab > 0
        with np.errstate(all='ignore'):
            W, Wx, Wy, sg, sgx, sgy = geo.fields(X, Y)
        z0 = lambda v: np.where(fl, v, 0.0)
        W, Wx, Wy = z0(W), z0(Wx), z0(Wy)
        sg, sgx, sgy = [z0(v) for v in sg], [z0(v) for v in sgx], [z0(v) for v in sgy]
        lx, dlx = l2(px / h - i); ly, dly = l2(py / h - j)
        N = np.einsum('ap,bq->abpq', lx, ly).reshape(9, *X.shape)
        Nx = np.einsum('ap,bq->abpq', dlx / h, ly).reshape(9, *X.shape)
        Ny = np.einsum('ap,bq->abpq', lx, dly / h).reshape(9, *X.shape)
        gx = Wx * N + W * Nx; gy = Wy * N + W * Ny
        psis = []
        for bi in thin:
            (a_, b_, c_, d_) = geo.bodies[bi]; t_ = b_ - a_; z1 = 0.5 * (a_ + b_) + 1j * (c_ + 0.5 * t_); z2 = 0.5 * (a_ + b_) + 1j * (d_ - 0.5 * t_)
            with np.errstate(all='ignore'):
                Z = X + 1j * Y; i1 = 1 / (Z - z1); i2 = 1 / (Z - z2)
                ps = z0(np.angle((Z - z1) / (Z - z2))); psx = z0((i1 - i2).imag); psy = z0((i1 - i2).real)
            def at(px_, py_):
                with np.errstate(all='ignore'):
                    v = np.angle((px_ + 1j * py_ - z1) / (px_ + 1j * py_ - z2))
                return float(np.nan_to_num(v)) if center else 0.0
            cn = np.array([at((2 * i + a) * h / 2, (2 * j + b) * h / 2) for a in range(3) for b in range(3)])[:, None, None]
            cv = [at((i + (t_ % 2)) * h, (j + t_ // 2) * h) for t_ in range(4)]
            psis.append((ps, cv))
            gx = np.concatenate([gx, gx[:9] * (ps - cn) + W * N * psx]); gy = np.concatenate([gy, gy[:9] * (ps - cn) + W * N * psy])
        wf = wt * fl
        nodes = np.array([(2 * i + a) * (2 * ny + 1) + (2 * j + b) for a in range(3) for b in range(3)])
        # scalar functions: 9 lattice + nb shares
        Gx = np.concatenate([gx, np.array(sgx).reshape(nb, *X.shape)]) if nb else gx
        Gy = np.concatenate([gy, np.array(sgy).reshape(nb, *X.shape)]) if nb else gy
        Ks = np.einsum('apq,bpq,pq->ab', Gx, Gx, wf) + np.einsum('apq,bpq,pq->ab', Gy, Gy, wf)
        colx = np.r_[np.concatenate([2 * nn * e + nodes for e in range(1 + ne)]), nl + 2 * np.arange(nb)]
        coly = np.r_[np.concatenate([2 * nn * e + nn + nodes for e in range(1 + ne)]), nl + 2 * np.arange(nb) + 1]
        for col in (colx, coly):
            AI.append(np.repeat(col, len(col))); AJ.append(np.tile(col, len(col))); AV.append(Ks.ravel())
        cols = np.r_[colx, coly]
        xi, eta = X / h - i, Y / h - j
        tests = {'P': [np.ones_like(X), xi - 0.5, eta - 0.5],
                 'V': [(1 - xi) * (1 - eta), xi * (1 - eta), (1 - xi) * eta, xi * eta]}
        tests['S'] = tests['V'] + [hq * z0(ps - cv[t_]) for (ps, cv) in psis for t_, hq in enumerate(tests['V'])]
        for b in range(1, nbit + 1):
            wb = wt * (plab == b)
            dvx = np.einsum('apq,pq->a', Gx, wb); dvy = np.einsum('apq,pq->a', Gy, wb)
            bits.append((i, j, b, wb.sum(), glab[Ix[np.argwhere(lab == b)[0][0]], Iy[np.argwhere(lab == b)[0][1]]],
                         cols, np.r_[dvx, dvy]))
            for k in kinds:
                T = np.array(tests['P' if k[0] == 'P' else ('S' if k == 'VS' else 'V')])
                D = np.concatenate([np.einsum('tpq,apq,pq->ta', T, Gx, wb),
                                    np.einsum('tpq,apq,pq->ta', T, Gy, wb)], axis=1)
                Mloc = np.einsum('tpq,spq,pq->ts', T, T, wb)
                r = np.array([rows[k][(i, j, b, t)] for t in range(len(T))])
                BI[k].append(np.repeat(r, len(cols))); BJ[k].append(np.tile(cols, len(r))); BV[k].append(D.ravel())
                MI[k].append(np.repeat(r, len(r))); MJ[k].append(np.tile(r, len(r))); MV[k].append(Mloc.ravel())
    A = sp.csr_matrix((np.concatenate(AV), (np.concatenate(AI), np.concatenate(AJ))), shape=(nd, nd))
    B = {k: sp.csr_matrix((np.concatenate(BV[k]), (np.concatenate(BI[k]), np.concatenate(BJ[k]))),
                          shape=(nrow[k], nd)) for k in kinds}
    M = {k: sp.csr_matrix((np.concatenate(MV[k]), (np.concatenate(MI[k]), np.concatenate(MJ[k]))),
                          shape=(nrow[k], nrow[k])) for k in kinds}
    return dict(A=A, B=B, M=M, nn=nn, nl=nl, nb=nb, bits=bits, ncomp=ncomp, vinfo=vinfo, nrow=nrow)


def solve(sys_, kind, reg=1e-13, eig=0):
    """Resistance matrix over the 2*nb lifts, solution fields, optional spectrum."""
    A, B, M = sys_['A'], sys_['B'][kind], sys_['M'][kind]
    nn, nb = sys_['nn'], sys_['nb']
    nl = sys_['nl']
    dA = A.diagonal()[:nl]
    act = np.where(dA > 1e-300)[0]
    sc = 1.0 / np.sqrt(dA[act])
    Sc = sp.diags(sc)
    Acc = (Sc @ A[act][:, act] @ Sc).tocsc()
    Acl = Sc @ A[act][:, nl:]
    All = A[nl:][:, nl:].toarray()
    md = M.diagonal()
    rs = 1.0 / np.sqrt(md)
    Rs = sp.diags(rs)
    Bc = (Rs @ B[:, act] @ Sc).tocsc()
    Bl = (Rs @ B[:, nl:]).toarray()
    m = B.shape[0]
    K = sp.bmat([[Acc, Bc.T], [Bc, -reg * sp.identity(m)]]).tocsc()
    lu = spl.splu(K)
    rhs = -np.vstack([Acl.toarray(), Bl])
    sol = lu.solve(rhs)
    c, p = sol[:len(act)], sol[len(act):]
    R = All + Acl.T.toarray() @ c + Bl.T @ p
    out = dict(R=R, c=c * sc[:, None], p=p * rs[:, None], act=act, m=m, nu=len(act))
    if eig:
        luA = spl.splu(Acc)
        X = luA.solve(Bc.T.toarray())
        S = Bc @ X
        S = 0.5 * (S + S.T)
        Ms = (Rs @ M @ Rs).toarray()
        mw, mv = la.eigh(Ms)
        keep = mw > 1e-12 * mw.max()
        T = mv[:, keep] / np.sqrt(mw[keep])
        ev = la.eigvalsh(T.T @ S @ T)
        out['ev'] = ev
        out['mlow'] = float(mw.min()); out['mdrop'] = int((~keep).sum())
        out['evd'] = la.eigvalsh(S)     # each row scaled alone
    return out


def diag(sys_, sol, U):
    """Leak numbers for the motion U (length 2*nb): net divergence of each connected
    fluid region, largest mean divergence of a bit, share of bits."""
    nn, nb = sys_['nn'], sys_['nb']
    z = np.zeros(sys_['nl'] + 2 * nb)
    z[sol['act']] = sol['c'] @ U
    z[sys_['nl']:] = U
    net = np.zeros(sys_['ncomp'] + 1); area = np.zeros(sys_['ncomp'] + 1)
    mx = 0.0; mxa = 0.0
    for (i, j, b, ar, comp, cols, dv) in sys_['bits']:
        d = dv @ z[cols]
        net[comp] += d; area[comp] += ar
        if abs(d) / ar > mx:
            mx, mxa = abs(d) / ar, ar
    return dict(net=net[1:].tolist(), area=area[1:].tolist(), maxmean=mx, maxmean_area=mxa)


def run(case):
    geo = Geo(case['nx'], case['ny'], case['h'], case['bodies'], case.get('q', 4), case.get('sub', 1))
    kinds = tuple(case.get('kinds', ['PL', 'PB', 'V', 'VC']))
    s = build(geo, kinds, tuple(case.get('thin', ())), case.get('center', 0))
    res = dict(case=case, ncomp=s['ncomp'], nrow=s['nrow'],
               vsplit=int(sum(1 for v in s['vinfo'].values() if v > 1)))
    Us = case.get('U', [])
    for k in kinds:
        o = solve(s, k, eig=case.get('eig', 0))
        r = dict(R=o['R'].tolist(), m=o['m'], nu=o['nu'])
        if 'ev' in o:
            r['ev'] = o['ev'][:8].tolist(); r['evtop'] = float(o['ev'][-1])
            r['evd'] = o['evd'][:8].tolist(); r['mlow'] = o['mlow']; r['mdrop'] = o['mdrop']
        r['diag'] = [diag(s, o, np.array(U, float)) for U in Us]
        res[k] = r
    return res


if __name__ == '__main__':
    cases = json.load(open(sys.argv[1]))
    sel = sys.argv[2] if len(sys.argv) > 2 else None
    out = []
    for c in cases:
        if sel and c.get('arm') != sel:
            continue
        r = run(c)
        out.append(r)
        print(json.dumps(r), flush=True)
