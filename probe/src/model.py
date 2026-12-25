"""Small 2-D cut-cell Stokes model: lattice Q2 times a wall weight, P1 rows per cell's wet part,
with an optional compliance c = 1/(K dt) on every row (c = 0: incompressible, the control).
Box [0,Lx]x[0,Ly] with no-slip sides, one disc moving with unit speed in x. mu = 1.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

Lx, Ly, R = 4.0, 3.5, 1.0
DIR = 0  # direction of the disc's unit motion (0: x, 1: y)
CAV = False  # True: the fluid is INSIDE the disc (a cavity), driven by a body force; no body


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def cell_points(x0, x1, y0, y1, xc, yc, n):
    """Quadrature of the wet part of a cell. Returns xl, xr, yl, yr (distances to the cell's four
    edges, each computed without cancellation where the piece touches that edge) and weights."""
    t, wt = gauss01(n)
    br = [x0, x1]
    for xb in (xc - R, xc + R):
        br.append(xb)
    for ys in (y0, y1):
        d2 = R * R - (ys - yc) ** 2
        if d2 > 0:
            br += [xc - np.sqrt(d2), xc + np.sqrt(d2)]
    br = sorted(b for b in set(br) if x0 <= b <= x1)
    out = [[], [], [], [], []]
    for xa, xb in zip(br[:-1], br[1:]):
        dx = xb - xa
        if dx <= 0:
            continue
        for tq, wq in zip(t, wt):
            xl = (xa - x0) + tq * dx
            xr = (x1 - xb) + (1 - tq) * dx
            s2 = R * R - (x0 + xl - xc) ** 2
            if CAV:
                ivs = [] if s2 <= 0 else [(max(y0, yc - np.sqrt(s2)), min(y1, yc + np.sqrt(s2)))]
            elif s2 <= 0:
                ivs = [(y0, y1)]
            else:
                s = np.sqrt(s2)
                ivs = [(y0, min(y1, yc - s)), (max(y0, yc + s), y1)]
            for ya, yb in ivs:
                ln = yb - ya
                if ln <= 0:
                    continue
                out[0].append(np.full(n, xl))
                out[1].append(np.full(n, xr))
                out[2].append((ya - y0) + t * ln)
                out[3].append((y1 - yb) + (1 - t) * ln)
                out[4].append(wq * dx * wt * ln)
    if not out[0]:
        return None
    return [np.concatenate(o) for o in out]


def lag(xi, xj):
    """Q2 Lagrange on [0,1] from xi and xj = 1 - xi (both given, no cancellation)."""
    N = np.stack([xj * (xj - xi), 4 * xi * xj, xi * (xi - xj)], 1)
    dN = np.stack([xi - 3 * xj, 4 * (xj - xi), 3 * xi - xj], 1)
    return N, dN


def fields(x, y, xc, yc, h):
    """weight w, lift q and their gradients."""
    dxc, dyc = x - xc, y - yc
    if CAV:
        d5 = (R * R - dxc * dxc - dyc * dyc) / (2 * R)
        g5 = -np.stack([dxc / R, dyc / R], 1)
        den = d5 + h
        return d5 / den, g5 * (h / den ** 2)[:, None], np.zeros_like(x), np.zeros((len(x), 2))
    d5 = (dxc * dxc + dyc * dyc - R * R) / (2 * R)
    g5 = np.stack([dxc / R, dyc / R], 1)
    ds = [x, Lx - x, y, Ly - y]
    gs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    T = sum(1 / d for d in ds)
    gT = np.zeros((len(x), 2))
    for d, g in zip(ds, gs):
        gT -= np.outer(1 / d ** 2, g)
    q = 1 / (1 + d5 * T)
    gq = -(q ** 2)[:, None] * (g5 * T[:, None] + d5[:, None] * gT)
    den = d5 + h + h * d5 * T
    w = d5 / den
    gden = g5 + h * (g5 * T[:, None] + d5[:, None] * gT)
    gw = g5 / den[:, None] - (d5 / den ** 2)[:, None] * gden
    return w, gw, q, gq


def assemble(h, xc, yc, n=10, ownbox=True, keep=False, vertex=False):
    nx, ny = int(round(Lx / h)), int(round(Ly / h))
    cells = {}
    for i in range(nx):
        for j in range(ny):
            p = cell_points(i * h, (i + 1) * h, j * h, (j + 1) * h, xc, yc, n)
            if p is not None and p[4].sum() > 0:
                cells[(i, j)] = p
    cnt = np.zeros((2 * nx + 1, 2 * ny + 1), int)
    for (i, j) in cells:
        cnt[2 * i:2 * i + 3, 2 * j:2 * j + 3] += 1
    idx = -np.ones_like(cnt)
    idx[cnt > 0] = np.arange((cnt > 0).sum())
    nn = int((cnt > 0).sum())
    rows, cols, vals = [], [], []
    br, bc, bv = [], [], []
    f = np.zeros(2 * nn)
    g = []
    z = []
    ELL = 0.0
    info = []
    kept = {}
    npc = 0
    vid = {}
    vr, vc, vv, vg, vm = [], [], [], {}, {}
    mr, mc, mv_ = [], [], []
    for (i, j), (xl, xr, yl, yr, W) in cells.items():
        x, y = i * h + xl, j * h + yl
        w, gw, q, gq = fields(x, y, xc, yc, h)
        Nx, dNx = lag(xl / h, xr / h)
        Ny, dNy = lag(yl / h, yr / h)
        loc = idx[2 * i:2 * i + 3, 2 * j:2 * j + 3]
        priv = cnt[2 * i:2 * i + 3, 2 * j:2 * j + 3] == 1
        N = np.einsum('qa,qb->qab', Nx, Ny)
        dN = np.stack([np.einsum('qa,qb->qab', dNx, Ny) / h, np.einsum('qa,qb->qab', Nx, dNy) / h], -1)
        used_box = False
        if ownbox:
            for fx in (0, 1):
                for fy in (0, 1):
                    m = np.zeros((3, 3), bool)
                    ax = (1, 2) if fx == 0 else (0, 1)
                    ay = (1, 2) if fy == 0 else (0, 1)
                    m[np.ix_(ax, ay)] = True
                    if np.array_equal(m, priv) and not used_box:
                        sx = (xl if fx == 0 else xr) / h
                        sy = (yl if fy == 0 else yr) / h
                        lx, ly = sx.max(), sy.max()
                        s, t = sx / lx, sy / ly
                        sgx = (1 if fx == 0 else -1) / (h * lx)
                        sgy = (1 if fy == 0 else -1) / (h * ly)
                        fs = [(s * t, t, s), (s * s * t, 2 * s * t, s * s), (s * t * t, t * t, 2 * s * t),
                              (s * s * t * t, 2 * s * t * t, 2 * s * s * t)]
                        k = 0
                        for a in ax:
                            for b in ay:
                                N[:, a, b] = fs[k][0]
                                dN[:, a, b, 0] = fs[k][1] * sgx
                                dN[:, a, b, 1] = fs[k][2] * sgy
                                k += 1
                        used_box = True
        if ownbox and not used_box:
            for fy in (0, 1):
                ay = (1, 2) if fy == 0 else (0, 1)
                m = np.zeros((3, 3), bool); m[:, ay] = True
                if np.array_equal(m, priv):
                    sy = (yl if fy == 0 else yr) / h; ly = sy.max(); t = sy / ly
                    sgy = (1 if fy == 0 else -1) / (h * ly)
                    for b, (T, dT) in zip(ay, ((t, np.ones_like(t)), (t * t, 2 * t))):
                        for a in range(3):
                            N[:, a, b] = Nx[:, a] * T
                            dN[:, a, b, 0] = dNx[:, a] / h * T
                            dN[:, a, b, 1] = Nx[:, a] * dT * sgy
                    used_box = True
        N = N.reshape(-1, 9)
        dN = dN.reshape(-1, 9, 2)
        G = N[:, :, None] * gw[:, None, :] + w[:, None, None] * dN  # grad of w N
        nodes = loc.reshape(-1)
        dof = np.stack([2 * nodes, 2 * nodes + 1], 1)  # (9,2)
        GG = np.einsum('q,qak,qbk->ab', W, G, G)
        GX = np.einsum('q,qaj,qbi->aibj', W, G, G)
        Al = GX.copy()
        for c_ in range(2):
            Al[:, c_, :, c_] += GG
        d = dof.reshape(-1)
        rows.append(np.repeat(d, 18)); cols.append(np.tile(d, 18)); vals.append(Al.reshape(-1))
        fl = np.zeros((9, 2))
        fl[:, DIR] -= np.einsum('q,qk,qak->a', W, gq, G)
        fl -= np.einsum('q,qi,qa->ai', W, gq, G[:, :, DIR])
        if CAV:
            bf = np.stack([np.sin(3 * x + 1), np.cos(2 * y) + x], 1)
            fl = np.einsum('q,qi,qa->ai', W * w, bf, N)
        np.add.at(f, d, fl.reshape(-1))
        ELL += np.sum(W * ((gq ** 2).sum(1) + gq[:, DIR] ** 2))
        # P1 rows, orthonormal on the piece, in the piece's own coordinates
        X = xl if xl.mean() < xr.mean() else -xr
        Y = yl if yl.mean() < yr.mean() else -yr
        V = W.sum()
        Xm, Ym = X - (W @ X) / V, Y - (W @ Y) / V
        ex, ey = max(np.abs(Xm).max(), 1e-300), max(np.abs(Ym).max(), 1e-300)
        raw = np.stack([np.ones_like(X), Xm / ex, Ym / ey], 1)
        Gm = raw.T @ (W[:, None] * raw)
        Lc = np.linalg.cholesky(Gm)
        psi = np.linalg.solve(Lc, raw.T).T
        Bl = np.einsum('q,qk,qai->kai', W, psi, G).reshape(3, 18)
        br.append(np.repeat(npc + np.arange(3), 18)); bc.append(np.tile(d, 3)); bv.append(Bl.reshape(-1))
        g.append(-(psi * (W * gq[:, DIR])[:, None]).sum(0))
        if vertex:
            a0, a1, b0, b1 = xr / h, xl / h, yr / h, yl / h
            hats = [(0, 0, a0 * b0), (1, 0, a1 * b0), (0, 1, a0 * b1), (1, 1, a1 * b1)]
            ids = [vid.setdefault((i + da, j + db), len(vid)) for (da, db, _) in hats]
            for a_, (_, _, pa_) in enumerate(hats):
                for b_, (_, _, pb_) in enumerate(hats):
                    mr.append(ids[a_]); mc.append(ids[b_]); mv_.append(np.sum(W * pa_ * pb_))
            for (da, db, ph) in hats:
                key = (i + da, j + db)
                k_ = vid.setdefault(key, len(vid))
                vr.append(np.full(18, k_)); vc.append(d); vv.append(np.einsum('q,qai->ai', W * ph, G).reshape(-1))
                vg[k_] = vg.get(k_, 0.0) - np.sum(W * ph * gq[:, DIR])
                vm[k_] = vm.get(k_, 0.0) + np.sum(W * ph * ph)
        z.append(psi.T @ W)
        info.append((i, j, V / h ** 2, used_box))
        if keep:
            # x - xref, y - yref about the piece's own centroid; psi = raw @ inv(Lc).T
            kept[(i, j)] = dict(row=npc, Xm=Xm, Ym=Ym, W=W, psi=psi, Lc=Lc, ex=ex, ey=ey,
                                xref=(i * h if X is xl else (i + 1) * h) + (W @ X) / V,
                                yref=(j * h if Y is yl else (j + 1) * h) + (W @ Y) / V)
        npc += 3
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * nn, 2 * nn))
    B = sp.csr_matrix((np.concatenate(bv), (np.concatenate(br), np.concatenate(bc))), shape=(npc, 2 * nn))
    if vertex:
        nv = len(vid)
        sc = 1 / np.sqrt(np.array([vm[k_] for k_ in range(nv)]))
        Bv = sp.diags(sc) @ sp.csr_matrix((np.concatenate(vv), (np.concatenate(vr), np.concatenate(vc))), shape=(nv, 2 * nn))
        gv = sc * np.array([vg[k_] for k_ in range(nv)])
        return dict(A=A, B=Bv.tocsr(), f=f, g=gv, z=1 / sc, ELL=ELL, info=info, nu=2 * nn, np=nv, kept=kept,
                    Bp=B, gp=np.concatenate(g), vmass=1 / sc ** 2,
                    Mp=(sp.diags(sc) @ sp.csr_matrix((mv_, (mr, mc)), shape=(nv, nv)) @ sp.diags(sc)).toarray())
    return dict(A=A, B=B, f=f, g=np.concatenate(g), z=np.concatenate(z), ELL=ELL, info=info, nu=2 * nn, np=npc, kept=kept)


def solve(m, c, lam_old=None):
    """Stationary point with compliance c on every row; the mean pressure is held at zero (a vent)."""
    A, B, f, g, z = m['A'], m['B'], m['f'], m['g'], m['z']
    nu, npc = m['nu'], m['np']
    s = 1 / np.sqrt(A.diagonal())
    S = sp.diags(s)
    As, Bs = S @ A @ S, B @ S
    zc = sp.csr_matrix(z[:, None] / np.linalg.norm(z))
    K = sp.bmat([[As, Bs.T, None], [Bs, -c * sp.identity(npc), zc], [None, zc.T, None]], format='csc')
    g_ = g if lam_old is None else g - c * lam_old
    rhs = np.concatenate([s * f, g_, [0.0]])
    lu = spl.splu(K)
    sol = lu.solve(rhs)
    sol += lu.solve(rhs - K @ sol)
    res = np.linalg.norm(rhs - K @ sol) / np.linalg.norm(rhs)
    u = s * sol[:nu]
    lam = sol[nu:nu + npc]
    D = m['ELL'] - 2 * f @ u + u @ (A @ u) + c * lam @ lam
    rowres = B @ u - g  # = c lam - z nu
    F = m['ELL'] - f @ u - g @ lam  # force on the disc along its motion (equals D when c = 0)
    return dict(D=D, F=F, u=u, lam=lam, res=res, rowres=rowres, vent=sol[-1])


def schur_eigs(m, c):
    A, B = m['A'], m['B']
    s = 1 / np.sqrt(A.diagonal())
    S = sp.diags(s)
    lu = spl.splu((S @ A @ S).tocsc())
    Bd = (B @ S).toarray()
    Sc = Bd @ lu.solve(Bd.T)
    Sc = 0.5 * (Sc + Sc.T)
    zc = m['z'] / np.linalg.norm(m['z'])
    P = np.eye(len(zc)) - np.outer(zc, zc)
    ev = np.linalg.eigvalsh(P @ Sc @ P + c * np.eye(len(zc)) + np.outer(zc, zc))
    return ev, Sc


def birth_pose(delta, phi_deg=35.0, P=(2.75, 2.0)):
    ph = np.deg2rad(phi_deg)
    return P[0] - (R + delta) * np.cos(ph), P[1] - (R + delta) * np.sin(ph)


def pressure_poly(m, lam):
    """Each piece's pressure as a linear function in global coordinates: (p0, px, py, xref, yref)."""
    out = {}
    for key, k in m['kept'].items():
        co = np.linalg.solve(k['Lc'].T, lam[k['row']:k['row'] + 3])
        out[key] = (co[0], co[1] / k['ex'], co[2] / k['ey'], k['xref'], k['yref'])
    return out


def reread(m, poly):
    """The old pressure read on the new pieces (same linear function; 0 in a newborn piece)."""
    lam = np.zeros(m['np'])
    for key, k in m['kept'].items():
        if key in poly:
            p0, px, py, xr, yr = poly[key]
            p = p0 + px * (k['Xm'] + k['xref'] - xr) + py * (k['Ym'] + k['yref'] - yr)
            lam[k['row']:k['row'] + 3] = k['psi'].T @ (k['W'] * p)
    return lam


def schur_gen(m):
    """Vertex rows: eigenvalues of the Schur complement against the hats' consistent mass (rows already scaled by own mass)."""
    import scipy.linalg as sl
    A, B = m['A'], m['B']
    s = 1 / np.sqrt(A.diagonal()); S = sp.diags(s)
    lu = spl.splu((S @ A @ S).tocsc())
    Bd = (B @ S).toarray()
    Sc = Bd @ lu.solve(Bd.T); Sc = 0.5 * (Sc + Sc.T)
    Mp = 0.5 * (m['Mp'] + m['Mp'].T)
    return sl.eigh(Sc, Mp, eigvals_only=True), np.linalg.eigvalsh(Mp)[0]
