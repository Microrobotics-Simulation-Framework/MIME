"""Small 2-D cut-cell code: Q2 lattice functions, rows 1,x,y on each piece of a cell, laws evaluated at points.
Geometry: none, a disc, or a plane y = y0 that is an interface or a wall. Everything is a sparse table at points:
N (value), Gx, Gy (gradient) by scalar function; laws act on the tables, so a law never sees the lattice."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl


def g01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def q2(t):
    return (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1),
            np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1))


class Disc:
    def __init__(s, c, R):
        s.c, s.R = np.array(c, float), float(R)

    def dist(s, x, y):
        X, Y = x - s.c[0], y - s.c[1]
        r = np.maximum(np.hypot(X, Y), 1e-300)
        return r - s.R, X / r, Y / r

    def weight(s, x, y, h):              # 1 / (1 + h Phi), Phi = 2 R / (r^2 - R^2), closed form of the wall integral
        X, Y = x - s.c[0], y - s.c[1]
        q = X * X + Y * Y - s.R ** 2
        a = 2 * s.R * h
        return q / (q + a), 2 * X * a / (q + a) ** 2, 2 * Y * a / (q + a) ** 2

    def side(s, x0, y0, h):              # least and largest distance to the wall over a cell
        px = np.clip(s.c[0], x0, x0 + h) - s.c[0]; py = np.clip(s.c[1], y0, y0 + h) - s.c[1]
        lo = np.hypot(px, py) - s.R
        hi = np.hypot(max(abs(x0 - s.c[0]), abs(x0 + h - s.c[0])), max(abs(y0 - s.c[1]), abs(y0 + h - s.c[1]))) - s.R
        return lo, hi

    def quad(s, x0, y0, h, inner, ell, n):
        """points of the cell by rays from the centre, split at the circle (and at a few layer lengths inside it)"""
        lo, hi = s.side(x0, y0, h)
        rad = [s.R + hi + h]
        rad += [s.R]
        if inner:
            if ell:
                rad += [s.R - k * ell for k in (1, 3, 7, 15, 40) if k * ell < s.R]
            rad += [0.0]
        Xc = np.array([x0, x0 + h, x0 + h, x0]) - s.c[0]; Yc = np.array([y0, y0, y0 + h, y0 + h]) - s.c[1]
        m = np.arctan2(y0 + h / 2 - s.c[1], x0 + h / 2 - s.c[0])
        rel = lambda X, Y: (np.arctan2(Y, X) - m + np.pi) % (2 * np.pi) - np.pi
        th0 = list(rel(Xc, Yc))
        gx, gw = g01(n)
        out = []
        for ro, ri in zip(rad[:-1], rad[1:]):
            th = list(th0)
            for r in (ro, ri):
                for v in (Xc[0], Xc[1]):
                    if abs(v) < r:
                        for sg in (1, -1):
                            yy = sg * np.sqrt(r * r - v * v)
                            if Yc[0] < yy < Yc[2]:
                                th.append(rel(v, yy))
                for v in (Yc[0], Yc[2]):
                    if abs(v) < r:
                        for sg in (1, -1):
                            xx = sg * np.sqrt(r * r - v * v)
                            if Xc[0] < xx < Xc[1]:
                                th.append(rel(xx, v))
            th = np.unique(np.array(th, float))
            for a, b in zip(th[:-1], th[1:]):
                if b - a < 1e-15:
                    continue
                t = m + a + (b - a) * gx
                cx, cy = np.cos(t), np.sin(t)
                with np.errstate(divide='ignore'):
                    tx = np.sort(np.stack([Xc[0] / cx, Xc[1] / cx]), 0); ty = np.sort(np.stack([Yc[0] / cy, Yc[2] / cy]), 0)
                r0 = np.maximum(np.maximum(tx[0], ty[0]), ri); r1 = np.minimum(np.minimum(tx[1], ty[1]), ro)
                if (r1 <= r0).any():
                    continue
                r = r0[:, None] + (r1 - r0)[:, None] * gx[None, :]
                wq = (gw * (b - a) * (r1 - r0))[:, None] * gw[None, :] * r
                out.append((s.c[0] + r * cx[:, None], s.c[1] + r * cy[:, None], wq, np.full(r.shape, 0 if ri >= s.R else 1)))
        if not out:
            return None
        return tuple(np.concatenate([o[k].ravel() for o in out]) for k in range(4))


class Plane:
    """porous (or solid) below y0, fluid above"""
    def __init__(s, y0):
        s.y0 = y0

    def dist(s, x, y):
        return y - s.y0, 0 * x, 1 + 0 * x

    def side(s, x0, y0, h):
        return y0 - s.y0, y0 + h - s.y0

    def quad(s, x0, y0, h, inner, ell, n):
        cuts = [y0, y0 + h]
        if y0 < s.y0 < y0 + h:
            cuts.append(s.y0)
        if inner and ell:
            cuts += [s.y0 - k * ell for k in (1, 3, 7, 15, 40) if y0 < s.y0 - k * ell < y0 + h]
        cuts = np.sort(cuts); gx, gw = g01(n); out = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            sd = 1 if (a + b) / 2 < s.y0 else 0
            if sd and not inner:
                continue
            X, Y = np.meshgrid(x0 + h * gx, a + (b - a) * gx, indexing='ij')
            out.append((X, Y, np.outer(gw, gw) * h * (b - a), np.full(X.shape, sd)))
        return tuple(np.concatenate([o[k].ravel() for o in out]) for k in range(4)) if out else None


class Grid:
    """mode: 'plain' (lattice functions only), 'ridge' (+ d_+ psi), 'layer' (+ d_+ psi + exp(-|d|/ell) psi), 'rigid' (w psi)"""
    def __init__(s, nx, ny, h, geo=None, mode='plain', ell=None, perx=False, ng=5, nc=8, x0=0.0, y0=0.0, pr=1, pl=1):
        # pr, pl: order (1 or 2) of the hats psi that carry the ridge and the layer function
        s.nx, s.ny, s.h, s.geo, s.mode, s.perx = nx, ny, h, geo, mode, perx
        Wx = 2 * nx if perx else 2 * nx + 1; Wy = 2 * ny + 1
        s.Wx, s.Wy = Wx, Wy
        nid = lambda a, b: (a % Wx if perx else a) + Wx * b
        I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij'); I, J = I.ravel(), J.ravel()
        nodes = np.stack([nid(2 * I + a, 2 * J + b) for b in range(3) for a in range(3)], 1)
        nn = Wx * Wy
        s.xn = x0 + (np.arange(nn) % Wx) * h / 2; s.yn = y0 + (np.arange(nn) // Wx) * h / 2
        a, b = np.arange(nn) % Wx, np.arange(nn) // Wx
        s.box = (b == 0) | (b == Wy - 1) | ((a == 0) | (a == Wx - 1) if not perx else False)
        lohi = np.array([geo.side(x0 + i * h, y0 + j * h, h) for i, j in zip(I, J)]) if geo else np.stack([np.ones(len(I)), 2 * np.ones(len(I))], 1)
        cut = (lohi[:, 0] < 0) & (lohi[:, 1] > 0)
        s.ncut = int(cut.sum())
        enr = np.zeros(nn, bool)
        if mode in ('ridge', 'layer', 'layer2', 'layerS'):
            enr[nodes[cut].ravel()] = True
        special = cut | enr[nodes].any(1)
        vert = (np.arange(nn) % Wx % 2 == 0) & (np.arange(nn) // Wx % 2 == 0)
        blocks = [] if mode in ('plain', 'rigid') else [('r', pr)] if mode == 'ridge' else [('r', pr), ('l', 2 if mode == 'layer2' else pl)]
        off, sets = nn, []
        for kind, o in blocks:
            e = enr & vert if o == 1 else enr
            sets.append((kind, o, e, np.cumsum(e) - 1, off)); off += int(e.sum())
        ne, nf = off - nn, off
        s.nn, s.ne, s.nf = nn, ne, nf
        gx, gw = g01(ng)
        X, Y = np.meshgrid(gx, gx, indexing='ij'); X, Y, WW = X.ravel(), Y.ravel(), np.outer(gw, gw).ravel()
        px, py, pw, pc, ps = [], [], [], [], []
        reg = np.where(~special & (lohi[:, 1] > 0 if mode == 'rigid' else True))[0]
        nq = len(X)
        px.append((x0 + I[reg][:, None] * h + h * X[None]).ravel()); py.append((y0 + J[reg][:, None] * h + h * Y[None]).ravel())
        pw.append(np.tile(WW * h * h, len(reg))); pc.append(np.repeat(reg, nq)); ps.append(np.repeat((lohi[reg, 1] <= 0).astype(int), nq))
        for k in np.where(special)[0]:
            q = geo.quad(x0 + I[k] * h, y0 + J[k] * h, h, mode != 'rigid', ell, nc)
            if q is None:
                continue
            px.append(q[0]); py.append(q[1]); pw.append(q[2]); ps.append(q[3]); pc.append(np.full(len(q[0]), k))
        x, y, w, c, sd = (np.concatenate(v) for v in (px, py, pw, pc, ps))
        s.x, s.y, s.w, s.cell, s.sd = x, y, w, c, sd
        s.nq = len(x)
        NX, DX = q2((x - x0) / h - I[c]); NY, DY = q2((y - y0) / h - J[c])
        V = np.stack([NX[:, a] * NY[:, b] for b in range(3) for a in range(3)], 1)
        Vx = np.stack([DX[:, a] * NY[:, b] for b in range(3) for a in range(3)], 1) / h
        Vy = np.stack([NX[:, a] * DY[:, b] for b in range(3) for a in range(3)], 1) / h
        P = np.arange(s.nq)[:, None] + np.zeros((1, 9), int)
        trip = []
        if mode == 'rigid':
            wt, wx, wy = geo.weight(x, y, h)
            trip.append((P, nodes[c], V * wt[:, None], Vx * wt[:, None] + V * wx[:, None], Vy * wt[:, None] + V * wy[:, None]))
            s.wbox = np.ones(nn); s.wbox[s.box] = geo.weight(s.xn[s.box], s.yn[s.box], h)[0]
        else:
            trip.append((P, nodes[c], V, Vx, Vy)); s.wbox = np.ones(nn)
        if ne:
            sel = np.where(enr[nodes[c]].any(1))[0]
            d, dx, dy = geo.dist(x[sel], y[sel]); o = (sd[sel] == 0) * 1.0
            tx, ty = (x[sel] - x0) / h - I[c[sel]], (y[sel] - y0) / h - J[c[sel]]
            HX, HY = np.stack([1 - tx, tx], 1), np.stack([1 - ty, ty], 1); dH = np.array([-1.0, 1.0]) / h
            v1 = np.stack([HX[:, a] * HY[:, b] for b in range(2) for a in range(2)], 1)
            v1x = np.stack([dH[a] * HY[:, b] for b in range(2) for a in range(2)], 1); v1y = np.stack([HX[:, a] * dH[b] for b in range(2) for a in range(2)], 1)
            for kind, od, e, eid, of in sets:
                nd = nodes[c[sel]] if od == 2 else nodes[c[sel]][:, [0, 2, 6, 8]]
                v, vx, vy = (V[sel], Vx[sel], Vy[sel]) if od == 2 else (v1, v1x, v1y)
                on = e[nd]; Pn = np.broadcast_to(sel[:, None], nd.shape)[on]
                if kind == 'r':
                    f, fd = o * d / h, o / h
                else:
                    f = np.where(o > 0, 1.0, np.exp(np.minimum(d, 0) / ell)); fd = np.where(o > 0, 0.0, f / ell)
                fx, fy = fd * dx, fd * dy
                if mode == 'layerS':                 # less the bilinear interpolant of f: the span does not change
                    X4 = x0 + (I[c[sel]][:, None] + np.array([0, 1, 0, 1])) * h; Y4 = y0 + (J[c[sel]][:, None] + np.array([0, 0, 1, 1])) * h
                    d4 = geo.dist(X4, Y4)[0]; f4 = np.maximum(d4, 0) / h if kind == 'r' else np.where(d4 > 0, 1.0, np.exp(np.minimum(d4, 0) / ell))
                    f, fx, fy = f - (v1 * f4).sum(1), fx - (v1x * f4).sum(1), fy - (v1y * f4).sum(1)
                trip.append((Pn, of + eid[nd[on]], (v * f[:, None])[on], (vx * f[:, None] + v * fx[:, None])[on], (vy * f[:, None] + v * fy[:, None])[on]))
        r = np.concatenate([t[0].ravel() for t in trip]); co = np.concatenate([t[1].ravel() for t in trip])
        mk = lambda k: sp.csr_matrix((np.concatenate([t[k].ravel() for t in trip]), (r, co)), shape=(s.nq, nf))
        s.N, s.Gx, s.Gy = mk(2), mk(3), mk(4)
        Z = sp.csr_matrix((s.nq, nf))
        s.Vu, s.Vv = sp.hstack([s.N, Z]).tocsr(), sp.hstack([Z, s.N]).tocsr()
        s.L = [sp.hstack([s.Gx, Z]).tocsr(), sp.hstack([s.Gy, Z]).tocsr(), sp.hstack([Z, s.Gx]).tocsr(), sp.hstack([Z, s.Gy]).tocsr()]
        r2 = np.sqrt(2)
        s.S = sp.vstack([r2 * s.L[0], r2 * s.L[3], s.L[1] + s.L[2]]).tocsr()      # |e| = shear rate
        # rows on pieces
        key = 2 * c + sd
        uk, s.pid = np.unique(key, return_inverse=True)
        s.npc = len(uk); s.pcell = uk // 2; s.pside = uk % 2
        A = np.bincount(s.pid, w); xm = np.bincount(s.pid, w * x) / A; ym = np.bincount(s.pid, w * y) / A
        s.area = A
        sc = np.sqrt(A)[s.pid]
        q = np.stack([np.ones(s.nq), (x - xm[s.pid]) / sc, (y - ym[s.pid]) / sc], 1)
        Pm = sp.csr_matrix((q.ravel(), (np.repeat(np.arange(s.nq), 3), (3 * s.pid[:, None] + np.arange(3)).ravel())), shape=(s.nq, 3 * s.npc))
        s.Pm = Pm
        s.B = (Pm.T @ sp.diags(w) @ (s.L[0] + s.L[3])).tocsr()
        dg = np.asarray(s.Gx.multiply(s.Gx).sum(0)).ravel()
        s.fixed = np.zeros(2 * nf, bool)
        dead = dg == 0
        s.fixed[:nf] |= dead; s.fixed[nf:] |= dead
        bb = np.zeros(nf, bool); bb[:nn] = s.box
        if ne:                       # enriched functions on box nodes are out
            for kind, o, e, eid, of in sets:
                bb[of:of + int(e.sum())] = s.box[e]
        s.bb = bb
        s.fixed[:nf] |= bb; s.fixed[nf:] |= bb
        s.free = np.where(~s.fixed)[0]

    def diri(s, fun):
        """vector of coefficients holding the box data (interpolated at the nodes)"""
        v = np.zeros(2 * s.nf); i = np.where(s.box)[0]
        ux, uy = fun(s.xn[i], s.yn[i])
        v[i] = ux / s.wbox[i]; v[s.nf + i] = uy / s.wbox[i]
        return v

    def chi(s, kind):
        """gradient tables (4 comps) and values of a test field: 1 (or a rotation) on the body, 0 on the box; needs no body function"""
        ins = np.ones(s.nn); ins[s.box] = 0
        c = s.geo.c
        V = {'x': (ins, 0 * ins), 'y': (0 * ins, ins), 'r': (-(s.yn - c[1]) * ins, (s.xn - c[0]) * ins)}[kind]
        return np.concatenate([np.pad(V[0], (0, s.nf - s.nn)), np.pad(V[1], (0, s.nf - s.nn))])


    def faces(s, fun=None, n=10):
        """mean-free fluxes: table F (faces x unknowns) of the volume flux through the wet part of every lattice face
        (towards +x or +y), and cells (behind, ahead), -1 outside the box. Row 1 of each piece becomes the sum of its face fluxes."""
        assert s.mode in ('rigid', 'plain')
        gx, gw = g01(n); h = s.h; r, co, va, beh, ahe, mid = [], [], [], [], [], []
        k = 0; wetc = np.zeros(s.nx * s.ny, bool); wetc[s.pcell] = True
        for o in range(2):
            na, nb = (s.nx, s.ny) if o == 0 else (s.ny, s.nx)
            for a in range(na if s.perx and o == 0 else na + 1):
                for b in range(nb):
                    cid = lambda q: q * s.ny + b if o == 0 else b * s.ny + q
                    c0 = cid(a - 1) if a > 0 else (cid(na - 1) if s.perx and o == 0 else -1); c1 = cid(a) if a < na else -1
                    if (c0 < 0 or not wetc[c0]) and (c1 < 0 or not wetc[c1]):
                        continue
                    pos = a * h; bits = [(b * h, b * h + h)]
                    if s.geo is not None:
                        cn, cs = (s.geo.c[0], s.geo.c[1]) if o == 0 else (s.geo.c[1], s.geo.c[0])
                        q = s.geo.R ** 2 - (pos - cn) ** 2
                        if q > 0:
                            q = np.sqrt(q); bits = [(b * h, min(b * h + h, cs - q)), (max(b * h, cs + q), b * h + h)]
                    use = c1 if c1 >= 0 else c0
                    i, j = use // s.ny, use % s.ny; row = np.zeros(9); got = False
                    for lo, hi in bits:
                        if hi <= lo:
                            continue
                        got = True; t = lo + (hi - lo) * gx; w = gw * (hi - lo)
                        X, Y = (np.full(n, pos), t) if o == 0 else (t, np.full(n, pos))
                        NX, NY = q2(X / h - i)[0], q2(Y / h - j)[0]
                        V = np.stack([NX[:, p] * NY[:, q_] for q_ in range(3) for p in range(3)], 1)
                        if s.mode == 'rigid':
                            w = w * s.geo.weight(X, Y, h)[0]
                        row += w @ V
                    if not got:
                        continue
                    nd = np.array([((2 * i + p) % s.Wx if s.perx else 2 * i + p) + s.Wx * (2 * j + q_) for q_ in range(3) for p in range(3)])
                    r += [k] * 9; co += list(nd + o * s.nf); va += list(row); beh.append(c0); ahe.append(c1); mid.append((pos, b * h + h / 2) if o == 0 else (b * h + h / 2, pos)); k += 1
        s.F = sp.csr_matrix((va, (r, co)), shape=(k, 2 * s.nf)); s.fb, s.fa, s.fmid = np.array(beh), np.array(ahe), np.array(mid)
        pc = np.full(s.nx * s.ny, -1); pc[s.pcell] = np.arange(s.npc); s.pc = pc
        pb = np.where(s.fb >= 0, pc[s.fb], -1); pa = np.where(s.fa >= 0, pc[s.fa], -1); s.pb, s.pa = pb, pa
        f = np.arange(k); D = sp.csr_matrix((np.r_[np.ones((pb >= 0).sum()), -np.ones((pa >= 0).sum())], (np.r_[pb[pb >= 0], pa[pa >= 0]], np.r_[f[pb >= 0], f[pa >= 0]])), shape=(s.npc, k))
        R1 = (D @ s.F).tocoo(); B = s.B.tolil(copy=True).tocsr()
        keep = np.ones(3 * s.npc); keep[::3] = 0
        s.B = (sp.diags(keep) @ B + sp.csr_matrix((R1.data, (3 * R1.row, R1.col)), shape=B.shape)).tocsr()

    def extend(s, m=2, lift=False):
        """m more unknowns (free) behind the fields"""
        pad = lambda A: sp.hstack([A, sp.csr_matrix((A.shape[0], m))]).tocsr()
        s.lift = lift; s.extra = m
        if lift:
            i = np.zeros(s.nf); i[:s.nn] = ~s.box; z = np.zeros(s.nq); n, gx, gy = s.N @ i, s.Gx @ i, s.Gy @ i
            two = lambda A, a, b: sp.hstack([A, sp.csr_matrix(np.stack([a, b], 1))]).tocsr(); s.R0 = (pad(s.Vu), pad(s.Vv)); r2 = np.sqrt(2)
            s.S = two(s.S, np.r_[r2 * gx, z, gy], np.r_[z, r2 * gy, gx]); s.Vu, s.Vv = two(s.Vu, n, z), two(s.Vv, z, n)
            s.B = two(s.B, s.Pm.T @ (s.w * gx), s.Pm.T @ (s.w * gy)); s.L = [two(s.L[0], gx, z), two(s.L[1], gy, z), two(s.L[2], z, gx), two(s.L[3], z, gy)]
        else:
            s.S, s.Vu, s.Vv, s.B, s.L = pad(s.S), pad(s.Vu), pad(s.Vv), pad(s.B), [pad(l) for l in s.L]
        s.fixed = np.r_[s.fixed, np.zeros(m, bool)]; s.free = np.where(~s.fixed)[0]


class Saddle:
    """min 1/2 x'Hx - g'x with rows, H definite; scaled direct solve"""
    def __init__(s, G, drop1=True):
        s.G = G; s.f = G.free
        B = G.B[:, s.f]
        n = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
        keep = n > 1e-14 * n.max()
        s.nlost = int((~keep).sum())
        if drop1:
            keep[0] = False
        s.rows = np.where(keep)[0]; s.rn = n[keep]
        s.B = sp.diags(1 / s.rn) @ B[s.rows]

    def solve(s, H, g, bu):
        """H full matrix, g full gradient load, bu: wanted value of B x on the rows"""
        f = s.f
        Hf = H[f][:, f]; d = 1 / np.sqrt(Hf.diagonal()); D = sp.diags(d)
        A = D @ Hf @ D; Bs = s.B @ D
        bn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); Bs = sp.diags(1 / bn) @ Bs
        K = sp.bmat([[A, Bs.T], [Bs, None]], format='csc')
        ne = getattr(s.G, 'extra', 0); nf = len(f)
        if ne:                               # the few dense columns (body velocity) are taken out by a small Schur step
            i = np.r_[np.arange(nf - ne), np.arange(nf, K.shape[0])]; e = np.arange(nf - ne, nf); K = K.tocsr()
            l0 = spl.splu(K[i][:, i].tocsc()); C = K[i][:, e].toarray(); Y = l0.solve(C); Sm = K[e][:, e].toarray() - C.T @ Y
            class Bordered:
                def solve(_, r):
                    y = l0.solve(r[i]); q = np.linalg.solve(Sm, r[e] - C.T @ y); z = np.empty_like(r); z[e] = q; z[i] = y - Y @ q; return z
            lu = Bordered()
        else:
            lu = spl.splu(K)
        b = np.concatenate([g[f] * d, bu[s.rows] / s.rn / bn])
        z = lu.solve(b)
        for _ in range(4 if ne else 1): z += lu.solve(b - K @ z)
        s.res = np.abs(K @ z - b).max() / max(np.abs(b).max(), 1e-300)
        x = np.zeros(H.shape[0]); x[f] = z[:len(f)] * d
        lam = np.zeros(s.G.B.shape[0]); lam[s.rows] = z[len(f):] / s.rn / bn
        s.A, s.Bs = A, Bs
        return x, lam

    def eigs(s, dense=1800):
        """least and largest eigenvalue of the scaled velocity block and of the scaled constraint operator"""
        try:
            n = s.A.shape[0]
            if n <= dense:
                A = s.A.toarray(); e = np.linalg.eigvalsh(A); lo, hi = e[0], e[-1]
                S = s.Bs @ np.linalg.solve(A, s.Bs.T.toarray()); q = 1 / np.sqrt(np.diag(S)); es = np.linalg.eigvalsh(q[:, None] * (S + S.T) / 2 * q)
                return [float(v) for v in (lo, hi, es[0], es[-1])]
            lo = spl.eigsh(s.A.tocsc(), k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
            return [float(lo), None, None, None]
        except Exception as ex:
            return [repr(ex)[:80]]


def visc(G, mu=1.0):
    return (G.S.T @ sp.diags(np.tile(G.w * mu, 3)) @ G.S).tocsr()


def mass(G, a=1.0):
    W = sp.diags(G.w * a)
    return (G.Vu.T @ W @ G.Vu + G.Vv.T @ W @ G.Vv).tocsr()


def relL2(G, v, fun, sel=None):
    ux, uy = fun(G.x, G.y); a, b = G.Vu @ v, G.Vv @ v
    w = G.w if sel is None else G.w * sel
    return float(np.sqrt((w * ((a - ux) ** 2 + (b - uy) ** 2)).sum() / (w * (ux ** 2 + uy ** 2)).sum()))
