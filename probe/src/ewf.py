"""2-D Stokes on a fixed Q2 lattice with weighted functions, for thin axis-aligned solids.

Velocity functions: lattice Q2 function times w = 1/(1 + h*Phi); Phi is the signed surface
integral (1/2) int n.(x-y)/|x-y|^3 ds over all solid surfaces (formula for a straight segment
as in the reference 2-D code's seg_phi, rewritten here for numpy arrays).
Rows: 1, x, y on each cell's fluid (rows='cell') or on each connected fluid part (rows='bit'),
row 1 as a sum of fluxes over wet faces with one rule a face.
Functions: funcs='shared' one unknown a lattice node; funcs='split' one unknown a lattice node
and connected fluid part of the node's support; funcs='band': shared, plus a second set N*w*E and
second rows (1,x,y)*E in the cells within d2 of the wall's line, E = c(d)*(n.nu) (continuous in the
fluid, +1 and -1 on the two sides within d1, zero beyond d2).
Lift of a moving piece b: Phi_b/Phi times its velocity (lift='plain'), or h*Phi_b*w ('hw');
with '...chamber' the lift is set to zero in fluid regions that do not touch b.
Solids are axis-aligned rectangles (x0, x1, y0, y1, piece); piece 0 is fixed and holds the box.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_GL = {}


def gl(n):
    if n not in _GL:
        x, w = np.polynomial.legendre.leggauss(n)
        _GL[n] = (0.5 * (x + 1), 0.5 * w)
    return _GL[n]


def panels(a, b, glo, ghi, lev, n):
    """Gauss points on [a,b], panels halved lev times towards each end that is flagged."""
    edges = [0.0, 1.0]
    if glo and ghi:
        e = [0.5 ** k for k in range(1, lev + 2)]
        edges = sorted(set([0.0] + e + [1 - v for v in e] + [1.0]))
    elif glo:
        edges = sorted(set([0.0] + [0.5 ** k for k in range(0, lev + 1)]))
    elif ghi:
        edges = sorted(set([1.0] + [1 - 0.5 ** k for k in range(0, lev + 1)]))
    x, w = gl(n)
    X = []
    W = []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        X.append(a + (b - a) * (e0 + (e1 - e0) * x))
        W.append((b - a) * (e1 - e0) * w)
    return np.concatenate(X), np.concatenate(W)


def seg_phi(seg, x, y):
    """Phi of one segment and its gradient. seg = (px, py, qx, qy, nx, ny), n points into the fluid."""
    px, py, qx, qy, nx, ny = seg
    L = np.hypot(qx - px, qy - py)
    tx, ty = (qx - px) / L, (qy - py) / L
    d = nx * (x - px) + ny * (y - py)
    s1 = tx * (px - x) + ty * (py - y)
    s2 = s1 + L
    r1 = np.hypot(d, s1)
    r2 = np.hypot(d, s2)
    same = s1 * s2 > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        Ia = (s2 * s2 - s1 * s1) / (r1 * r2 * (s2 * r1 + s1 * r2))
        Ib = (s2 / r2 - s1 / r1) / (d * d)
    I3 = np.where(same, Ia, Ib)
    f = 0.5 * d * I3
    gn = -0.5 * (I3 + (s2 / r2 ** 3 - s1 / r1 ** 3))
    gt = -0.5 * d * (r2 ** -3 - r1 ** -3)
    return f, gn * nx + gt * tx, gn * ny + gt * ty


def q2(s):
    return (np.stack([2 * (s - 0.5) * (s - 1), 4 * s * (1 - s), 2 * s * (s - 0.5)], -1),
            np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1], -1))


class Rig:
    def __init__(self, Nx, Ny, h, rects, npiece, funcs='shared', rows='cell', lift='plain',
                 mu=1.0, ng=6, nf=8, visc=None, thin=0, d1=2.0, d2=3.5, ffun='none'):
        self.ffun = ffun
        self.Nx, self.Ny, self.h = Nx, Ny, h
        self.rects = rects
        self.npiece = npiece
        self.funcs, self.rows, self.lift, self.mu, self.ng, self.nf = funcs, ('cell' if funcs == 'band' else rows), lift, mu, ng, nf
        self.visc = visc
        self.inc, self.inc2, self.egid, self.ne = set(), set(), {}, 0
        if funcs == 'band':                 # the thin wall as a line with two sides: rects[thin], vertical
            r = rects[thin]
            self.xm = 0.5 * (r[0] + r[1])
            self.xL, self.xR = r[0], r[1]
            self.btip = r[3] if r[3] < Ny * h else np.inf
            self.d1, self.d2 = d1 * h, d2 * h
        self.geometry()
        self.dofs()
        self.assemble()

    # ---------------------------------------------------------------- geometry
    def geometry(self):
        Nx, Ny, h = self.Nx, self.Ny, self.h
        Lx, Ly = Nx * h, Ny * h
        lx = [i * h for i in range(Nx + 1)]
        ly = [j * h for j in range(Ny + 1)]
        ex = [v for r in self.rects for v in r[:2] if 0 < v < Lx]
        ey = [v for r in self.rects for v in r[2:4] if 0 < v < Ly]
        X = np.array(sorted(set(lx + ex)))
        Y = np.array(sorted(set(ly + ey)))
        self.X, self.Y = X, Y
        self.ix = np.searchsorted(X, np.array(lx))
        self.iy = np.searchsorted(Y, np.array(ly))
        xc, yc = 0.5 * (X[1:] + X[:-1]), 0.5 * (Y[1:] + Y[:-1])
        own = -np.ones((len(xc), len(yc)), int)
        for (x0, x1, y0, y1, k) in self.rects:
            m = ((xc > x0) & (xc < x1))[:, None] & ((yc > y0) & (yc < y1))[None, :]
            own[m] = k
        self.own = own                      # -1 fluid, else the piece of the solid
        P, Q = own.shape
        pad = np.zeros((P + 2, Q + 2), int)  # the box is piece 0
        pad[1:-1, 1:-1] = own
        self.pad = pad
        # global connected fluid regions
        reg = -np.ones((P, Q), int)
        nreg = 0
        for p in range(P):
            for q in range(Q):
                if own[p, q] == -1 and reg[p, q] < 0:
                    st = [(p, q)]
                    reg[p, q] = nreg
                    while st:
                        a, b = st.pop()
                        for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                            if 0 <= c < P and 0 <= d < Q and own[c, d] == -1 and reg[c, d] < 0:
                                reg[c, d] = nreg
                                st.append((c, d))
                    nreg += 1
        self.reg, self.nreg = reg, nreg
        touch = np.zeros((nreg, self.npiece), bool)
        segs = []                           # (px,py,qx,qy,nx,ny,piece) on the sub-grid
        for p in range(P):
            for q in range(Q):
                if own[p, q] != -1:
                    continue
                for (dp, dq) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    k = pad[p + 1 + dp, q + 1 + dq]
                    if k == -1:
                        continue
                    touch[reg[p, q], k] = True
                    if dp:
                        xx = X[p + (dp > 0)]
                        segs.append((xx, Y[q], xx, Y[q + 1], -dp, 0, k))
                    else:
                        yy = Y[q + (dq > 0)]
                        segs.append((X[p], yy, X[p + 1], yy, 0, -dq, k))
        self.touch = touch
        # merge collinear neighbours
        groups = {}
        for s in segs:
            vert = s[4] != 0
            key = (vert, s[0] if vert else s[1], s[4], s[5], s[6])
            groups.setdefault(key, []).append((s[1], s[3]) if vert else (s[0], s[2]))
        merged = []
        for key, iv in groups.items():
            iv.sort()
            a, b = iv[0]
            out = []
            for c, d in iv[1:]:
                if c == b:
                    b = d
                else:
                    out.append((a, b))
                    a, b = c, d
            out.append((a, b))
            vert, c0, nx, ny, k = key
            for a, b in out:
                merged.append(((c0, a, c0, b, nx, ny) if vert else (a, c0, b, c0, nx, ny), k))
        self.segs = merged
        # break lines for the quadrature's grading: rectangle edges with their extent
        self.vedges = [(v, r[2], r[3]) for r in self.rects for v in r[:2]]
        self.hedges = [(v, r[0], r[1]) for r in self.rects for v in r[2:4]]
        tmin = min([min(r[1] - r[0], r[3] - r[2]) for r in self.rects] + [h])
        self.lev = int(np.ceil(np.log2(0.5 * h / (0.03 * np.sqrt(h * tmin))))) + 1
        # connected parts ("bits") of each lattice cell
        self.bits = {}
        for i in range(Nx):
            for j in range(Ny):
                p0, p1, q0, q1 = self.ix[i], self.ix[i + 1], self.iy[j], self.iy[j + 1]
                lab = -np.ones((p1 - p0, q1 - q0), int)
                nb = 0
                for p in range(p1 - p0):
                    for q in range(q1 - q0):
                        if own[p0 + p, q0 + q] == -1 and lab[p, q] < 0:
                            st = [(p, q)]
                            lab[p, q] = nb
                            while st:
                                a, b = st.pop()
                                for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                                    if 0 <= c < p1 - p0 and 0 <= d < q1 - q0 and own[p0 + c, q0 + d] == -1 and lab[c, d] < 0:
                                        lab[c, d] = nb
                                        st.append((c, d))
                            nb += 1
                self.bits[i, j] = (lab, nb)
        # wet face intervals: (cellA, bitA, cellB, bitB, vertical?, coordinate, lo, hi)
        faces = []
        for i in range(1, Nx):
            p = self.ix[i]
            for j in range(Ny):
                for q in range(self.iy[j], self.iy[j + 1]):
                    if own[p - 1, q] == -1 and own[p, q] == -1:
                        la = self.bits[i - 1, j][0][-1, q - self.iy[j]]
                        lb = self.bits[i, j][0][0, q - self.iy[j]]
                        faces.append(((i - 1, j), la, (i, j), lb, True, X[p], Y[q], Y[q + 1]))
        for j in range(1, Ny):
            q = self.iy[j]
            for i in range(Nx):
                for p in range(self.ix[i], self.ix[i + 1]):
                    if own[p, q - 1] == -1 and own[p, q] == -1:
                        la = self.bits[i, j - 1][0][p - self.ix[i], -1]
                        lb = self.bits[i, j][0][p - self.ix[i], 0]
                        faces.append(((i, j - 1), la, (i, j), lb, False, Y[q], X[p], X[p + 1]))
        self.faces = faces

    # ---------------------------------------------------------------- unknowns
    def dofs(self):
        Nx, Ny = self.Nx, self.Ny
        link = {}
        for f in self.faces:
            link.setdefault((f[0], f[2]), set()).add((f[1], f[3]))
        gid = {}
        n = 0
        for I in range(2 * Nx + 1):
            ci = [I // 2 - 1, I // 2] if I % 2 == 0 else [I // 2]
            for J in range(2 * Ny + 1):
                cj = [J // 2 - 1, J // 2] if J % 2 == 0 else [J // 2]
                cells = [(i, j) for i in ci for j in cj if 0 <= i < Nx and 0 <= j < Ny]
                items = [(c, b) for c in cells for b in range(self.bits[c][1])]
                if not items:
                    continue
                par = {it: it for it in items}

                def find(a):
                    while par[a] != a:
                        par[a] = par[par[a]]
                        a = par[a]
                    return a
                if self.funcs in ('shared', 'band'):
                    for it in items[1:]:
                        par[find(it)] = find(items[0])
                else:
                    for ca in cells:
                        for cb in cells:
                            for (la, lb) in link.get((ca, cb), ()):
                                par[find((ca, la))] = find((cb, lb))
                roots = {}
                for it in items:
                    r = find(it)
                    if r not in roots:
                        roots[r] = n
                        n += 1
                    (i, j), b = it
                    gid[i, j, b, (I - 2 * i) + 3 * (J - 2 * j)] = roots[r]
        self.gid, self.ns = gid, n
        self.fdof, self.nface = {}, 0
        if self.ffun != 'none':
            h = self.h
            grp = {}
            for f in self.faces:
                key = (f[0], f[2]) if self.ffun == 'face' else ((f[0], f[1], f[2], f[3]) if self.ffun == 'bit' else f)
                grp.setdefault(key, []).append(f)
            if self.ffun == 'ival':         # join the sub-grid's pieces of one wet interval
                g2 = {}
                for f in self.faces:
                    g2.setdefault((f[0], f[1], f[2], f[3]), []).append(f)
                grp = {}
                for k, fl in g2.items():
                    fl.sort(key=lambda f: f[6])
                    run = [fl[0]]
                    for f in fl[1:]:
                        if f[6] == run[-1][7]:
                            run.append(f)
                        else:
                            grp[k + (run[0][6],)] = run
                            run = [f]
                    grp[k + (run[0][6],)] = run
            for key, fl in grp.items():
                s1 = s2 = 0.0
                for f in fl:
                    t, wt = panels(f[6], f[7], True, True, self.lev, self.nf)
                    fx, fy = (np.full_like(t, f[5]), t) if f[4] else (t, np.full_like(t, f[5]))
                    w = self.fields(fx, fy)[0]
                    s1 += wt @ w
                    s2 += wt @ (w * w)
                f = fl[0]
                a0 = f[0][1] * h if f[4] else f[0][0] * h
                rec = (self.ns + self.nface, f[4], f[5], a0, s1 * s1 / s2, h)
                if self.ffun == 'ival':     # s runs over the wet interval; zero outside it
                    rec = (self.ns + self.nface, f[4], f[5], fl[0][6], s1 * s1 / s2, fl[-1][7] - fl[0][6])
                self.nface += 1
                if self.ffun == 'face':
                    tg = [(c, b) for c in (f[0], f[2]) for b in range(self.bits[c][1])]
                else:
                    tg = [(f[0], f[1]), (f[2], f[3])]
                for (c, b) in tg:
                    self.fdof.setdefault((c[0], c[1], b), []).append(rec)
            self.ns += self.nface
        if self.funcs == 'band':
            h = self.h
            for i in range(Nx):
                for j in range(Ny):
                    dx = max(i * h - self.xm, self.xm - (i + 1) * h, 0.0)
                    dy = max(j * h - self.btip, 0.0)
                    if np.hypot(dx, dy) < self.d2:
                        self.inc.add((i, j))
            for (i, j) in sorted(self.inc):
                for a in range(9):
                    key = (2 * i + a % 3, 2 * j + a // 3)
                    if key not in self.egid:
                        self.egid[key] = self.ns + self.ne
                        self.ne += 1
            self.ns += self.ne
            # a second-set function lives on every cell of its node's support
            self.inc2 = set((i + a, j + b) for (i, j) in self.inc for a in (-1, 0, 1) for b in (-1, 0, 1)
                            if 0 <= i + a < Nx and 0 <= j + b < Ny)

    def side(self, x0, x1, y1):
        """+1 / -1 if the box [x0,x1] up to height y1 lies on one side of the wall's line and behind its end, else 0.
        Only a shift inside the span: it changes the writing, never the space."""
        if y1 > self.btip or max(x0 - self.xm, self.xm - x1) >= self.d1:
            return 0.0
        return 1.0 if x0 >= self.xL else (-1.0 if x1 <= self.xR else 0.0)

    def both(self, x0, x1, y1):
        """does the box hold fluid of both sides, or reach past the wall's end near its line? Then the two
        functions are written as N w (1+E)/2 and N w (1-E)/2 (the same span)."""
        return x0 < self.xL and x1 > self.xR

    def Efun(self, x, y):
        """E = c(d) * (n . nu): d the distance to the wall's line, n the direction from its nearest point."""
        dx = x - self.xm
        dy = np.maximum(y - self.btip, 0.0)
        r = np.hypot(dx, dy)
        sd = (r - self.d1) / (self.d2 - self.d1)
        sd = np.clip(sd, 0.0, 1.0)
        c = 1 - 3 * sd ** 2 + 2 * sd ** 3
        cp = (-6 * sd + 6 * sd ** 2) / (self.d2 - self.d1)
        nn = np.where(dy > 0, dx / np.where(r > 0, r, 1.0), np.sign(dx))    # exactly +1 or -1 behind the end
        E = c * nn
        Ex = cp * dx * dx / r ** 2 + c * dy * dy / r ** 3      # exactly zero where E is constant
        Ey = cp * dx * dy / r ** 2 - c * dx * dy / r ** 3
        return E, Ex, Ey

    def psi(self, i, j, x, y, cx, cy, sx, sy):
        """row functions and their gradients at points."""
        one = np.ones_like(x)
        P = [one, (x - cx) / sx, (y - cy) / sy]
        G = [np.zeros((len(x), 2)), np.stack([one / sx, 0 * one], 1), np.stack([0 * one, one / sy], 1)]
        if (i, j) in self.inc:
            h = self.h
            E, Ex, Ey = self.Efun(x, y)
            dE = np.stack([Ex, Ey], 1)
            if self.both(i * h, (i + 1) * h, (j + 1) * h):
                for k in range(3):
                    P.append(P[k] * (1 - E) / 2)
                    G.append(G[k] * ((1 - E) / 2)[:, None] - 0.5 * P[k][:, None] * dE)
                    G[k] = G[k] * ((1 + E) / 2)[:, None] + 0.5 * P[k][:, None] * dE
                    P[k] = P[k] * (1 + E) / 2
            else:
                E = E - self.side(i * h, (i + 1) * h, (j + 1) * h)
                for k in range(3):
                    P.append(P[k] * E)
                    G.append(G[k] * E[:, None] + P[k][:, None] * dE)
        return np.stack(P, 1), np.stack(G, 1)

    # ---------------------------------------------------------------- fields
    def fields(self, x, y):
        """w, grad w, and for each moving piece q_b and its gradient, at points."""
        F = np.zeros((self.npiece,) + x.shape)
        Gx = np.zeros_like(F)
        Gy = np.zeros_like(F)
        for s, k in self.segs:
            f, gx, gy = seg_phi(s, x, y)
            F[k] += f
            Gx[k] += gx
            Gy[k] += gy
        Ph, Px, Py = F.sum(0), Gx.sum(0), Gy.sum(0)
        w = 1 / (1 + self.h * Ph)
        wx, wy = -self.h * Px * w * w, -self.h * Py * w * w
        if self.lift.startswith('hw'):          # lift h * Phi_b * w: the same layer as w at every wall
            q = self.h * F[1:] * w
            qx = self.h * (Gx[1:] * w + F[1:] * wx)
            qy = self.h * (Gy[1:] * w + F[1:] * wy)
        else:                                   # lift Phi_b / Phi
            q = F[1:] / Ph
            qx = (Gx[1:] * Ph - F[1:] * Px) / Ph ** 2
            qy = (Gy[1:] * Ph - F[1:] * Py) / Ph ** 2
        return w, wx, wy, q, qx, qy

    def grade(self, a, b, lo, hi, edges):
        """flags: is a solid edge line within h/2 of end a / end b (its extent near [lo,hi])."""
        h = self.h
        ga = gb = False
        for (v, e0, e1) in edges:
            if e1 < lo - 0.5 * h or e0 > hi + 0.5 * h:
                continue
            if abs(v - a) < 0.5 * h:
                ga = True
            if abs(v - b) < 0.5 * h:
                gb = True
        return ga, gb

    # ---------------------------------------------------------------- assembly
    def assemble(self):
        Nx, Ny, h, X, Y = self.Nx, self.Ny, self.h, self.X, self.Y
        nl = self.npiece - 1
        nv = 2 * self.ns
        ntot = nv + 2 * nl
        ai, aj, av = [], [], []
        bi, bj, bv = [], [], []
        nrow = 0
        byface = {}
        for f in self.faces:
            byface.setdefault((f[0], f[1]), []).append((f, +1))
            byface.setdefault((f[2], f[3]), []).append((f, -1))
        self.rowinfo = []
        self.bitvol = {}
        for (i, j), (lab, nb) in self.bits.items():
            p0, q0 = self.ix[i], self.iy[j]
            x0c, y0c = i * h, j * h
            cellrow = None
            for b in range(nb):
                sub = np.argwhere(lab == b)
                XS, YS, WS = [], [], []
                nr = 6 if (i, j) in self.inc else 3
                surf = np.zeros((nl, 2, nr))
                bx0 = min(X[p0 + p] for p, q in sub); bx1 = max(X[p0 + p + 1] for p, q in sub)
                by0 = min(Y[q0 + q] for p, q in sub); by1 = max(Y[q0 + q + 1] for p, q in sub)
                if self.rows == 'bit':
                    cx, cy, sx, sy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0
                else:
                    cx, cy, sx, sy = x0c + 0.5 * h, y0c + 0.5 * h, h, h
                for p, q in sub:
                    xa, xb, ya, yb = X[p0 + p], X[p0 + p + 1], Y[q0 + q], Y[q0 + q + 1]
                    g = self.grade(xa, xb, ya, yb, self.vedges)
                    xs, wxs = panels(xa, xb, g[0], g[1], self.lev, self.ng)
                    g = self.grade(ya, yb, xa, xb, self.hedges)
                    ys, wys = panels(ya, yb, g[0], g[1], self.lev, self.ng)
                    XS.append(np.repeat(xs, len(ys)))
                    YS.append(np.tile(ys, len(xs)))
                    WS.append(np.repeat(wxs, len(ys)) * np.tile(wys, len(xs)))
                    for (dp, dq) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        k = self.pad[p0 + p + 1 + dp, q0 + q + 1 + dq]
                        if k > 0:
                            if dp:
                                t, wt = panels(ya, yb, True, True, self.lev, self.nf)
                                fx, fy = np.full_like(t, xa if dp < 0 else xb), t
                            else:
                                t, wt = panels(xa, xb, True, True, self.lev, self.nf)
                                fx, fy = t, np.full_like(t, ya if dq < 0 else yb)
                            ps, _ = self.psi(i, j, fx, fy, cx, cy, sx, sy)
                            surf[k - 1, 0 if dp else 1] += (dp + dq) * (wt @ ps)
                x, y, wq = np.concatenate(XS), np.concatenate(YS), np.concatenate(WS)
                self.bitvol[i, j, b] = wq.sum()
                ph, dph = self.basis(i, j, b, x, y)           # (npt, nf), (npt, nf, 2)
                nfun = ph.shape[1]
                mu = self.mu if self.visc is None else self.visc(0.5 * (bx0 + bx1), 0.5 * (by0 + by1))
                S = np.einsum('q,qad,qbd->ab', wq, dph, dph)
                T = np.einsum('q,qad,qbc->acbd', wq, dph, dph)
                Al = mu * (np.einsum('ab,cd->acbd', S, np.eye(2)) + T)
                sid = np.array([self.gid[i, j, b, a] for a in range(9)])
                if (i, j) in self.inc2:
                    sid = np.concatenate([sid, [e for e in (self.egid.get((2 * i + a % 3, 2 * j + a // 3), -1)
                                                              for a in range(9)) if e >= 0]])
                sid = np.concatenate([sid, [r[0] for r in self.fdof.get((i, j, b), ())]]).astype(int)
                nsc = len(sid)
                ids = np.concatenate([np.stack([2 * sid, 2 * sid + 1], 1).ravel(),
                                      nv + np.arange(2 * nl)])
                Al = Al.reshape(2 * nfun, 2 * nfun)
                ai.append(np.repeat(ids, len(ids))); aj.append(np.tile(ids, len(ids))); av.append(Al.ravel())
                # rows: 1, x, y
                ps, dps = self.psi(i, j, x, y, cx, cy, sx, sy)
                R = -np.einsum('q,qrc,qf->rfc', wq, dps, ph)
                for f, sgn in byface.get(((i, j), b), ()):
                    vert, c0, lo, hi = f[4], f[5], f[6], f[7]
                    t, wt = panels(lo, hi, True, True, self.lev, self.nf)
                    fx, fy = (np.full_like(t, c0), t) if vert else (t, np.full_like(t, c0))
                    pf, _ = self.basis(i, j, b, fx, fy)
                    c = 0 if vert else 1
                    psf, _ = self.psi(i, j, fx, fy, cx, cy, sx, sy)
                    R[:, :, c] += sgn * np.einsum('q,qr,qf->rf', wt, psf, pf)
                for k in range(nl):
                    for c in range(2):
                        R[:, nsc + k, c] += surf[k, c]
                if self.rows == 'bit' or cellrow is None:
                    r0 = nrow
                    nrow += nr
                    cellrow = r0
                    self.rowinfo.append((i, j, b, self.reg[p0 + sub[0][0], q0 + sub[0][1]]))
                else:
                    r0 = cellrow
                Rf = R.reshape(nr, 2 * nfun)
                for r in range(nr):
                    bi.append(np.full(len(ids), r0 + r)); bj.append(ids); bv.append(Rf[r])
        A = sp.coo_matrix((np.concatenate(av), (np.concatenate(ai), np.concatenate(aj))), shape=(ntot, ntot)).tocsr()
        B = sp.coo_matrix((np.concatenate(bv), (np.concatenate(bi), np.concatenate(bj))), shape=(nrow, ntot)).tocsr()
        self.A, self.B, self.nv, self.nl, self.nrow = A, B, nv, nl, nrow

    def basis(self, i, j, b, x, y):
        h = self.h
        Nx_, dNx = q2((x - i * h) / h)
        Ny_, dNy = q2((y - j * h) / h)
        w, wx, wy, q, qx, qy = self.fields(x, y)
        N = (Nx_[:, :, None] * Ny_[:, None, :])           # a = ax + 3 ay -> index [ax, ay]
        N = N.transpose(0, 2, 1).reshape(len(x), 9)
        Dx = (dNx[:, :, None] * Ny_[:, None, :]).transpose(0, 2, 1).reshape(len(x), 9) / h
        Dy = (Nx_[:, :, None] * dNy[:, None, :]).transpose(0, 2, 1).reshape(len(x), 9) / h
        ph = N * w[:, None]
        dx = Dx * w[:, None] + N * wx[:, None]
        dy = Dy * w[:, None] + N * wy[:, None]
        if (i, j) in self.inc2:
            E, Ex, Ey = self.Efun(x, y)
            has = [a for a in range(9) if (2 * i + a % 3, 2 * j + a // 3) in self.egid]
            box = [(max(i - (a % 3 == 0), 0) * h, min(i + 1 + (a % 3 == 2), self.Nx) * h,
                    min(j + 1 + (a // 3 == 2), self.Ny) * h) for a in range(9)]
            sh = np.array([self.side(*bx) for bx in box])
            bo = np.array([self.both(*bx) and (2 * i + a % 3, 2 * j + a // 3) in self.egid for a, bx in enumerate(box)])
            # second function: N w (E - s), or N w (1 - E)/2 where the first becomes N w (1 + E)/2
            m2 = np.where(bo[None, :], (1 - E[:, None]) / 2, E[:, None] - sh[None, :])
            g2 = np.where(bo, -0.5, 1.0)
            m1 = np.where(bo[None, :], (1 + E[:, None]) / 2, 1.0)
            g1 = np.where(bo, 0.5, 0.0)
            p2, dx2, dy2 = ph * m2, dx * m2 + ph * g2 * Ex[:, None], dy * m2 + ph * g2 * Ey[:, None]
            ph, dx, dy = ph * m1, dx * m1 + ph * g1 * Ex[:, None], dy * m1 + ph * g1 * Ey[:, None]
            # careful: ph was changed above; p2, dx2, dy2 were built from the plain N w first
            ph, dx, dy = (np.concatenate([ph, p2[:, has]], 1), np.concatenate([dx, dx2[:, has]], 1),
                          np.concatenate([dy, dy2[:, has]], 1))
        for (fid, vert, c0, a0, l, ls) in self.fdof.get((i, j, b), ()):
            s = ((y - a0) if vert else (x - a0)) / ls
            n = (x - c0) if vert else (y - c0)
            bub, dbub = 4 * s * (1 - s), (4 - 8 * s) / ls
            ins = (np.abs(n) < 0.5 * l) & (s > 0) & (s < 1)
            bub, dbub = np.where((s > 0) & (s < 1), bub, 0.0), np.where((s > 0) & (s < 1), dbub, 0.0)
            Bn = np.where(ins, 1 - (2 * n / l) ** 2, 0.0)
            dBn = np.where(ins, -8 * n / l ** 2, 0.0)
            Fs, Fn = w * dbub * Bn, w * bub * dBn
            ph = np.concatenate([ph, (w * bub * Bn)[:, None]], 1)
            dx = np.concatenate([dx, (wx * bub * Bn + (Fn if vert else Fs))[:, None]], 1)
            dy = np.concatenate([dy, (wy * bub * Bn + (Fs if vert else Fn))[:, None]], 1)
        if self.nl_():
            on = np.ones(self.npiece - 1)
            if self.lift.endswith('chamber'):
                lab = self.bits[i, j][0]
                p, qq = np.argwhere(lab == b)[0]
                on = self.touch[self.reg[self.ix[i] + p, self.iy[j] + qq], 1:].astype(float)
            ph = np.concatenate([ph, (q * on[:, None]).T], 1)
            dx = np.concatenate([dx, (qx * on[:, None]).T], 1)
            dy = np.concatenate([dy, (qy * on[:, None]).T], 1)
        return ph, np.stack([dx, dy], -1)

    def nl_(self):
        return self.npiece - 1

    # ---------------------------------------------------------------- solve
    def solve(self, g, eigs=False):
        """g: velocities of the moving pieces (2*nl). Returns forces on them and diagnostics."""
        nv = self.nv
        A, B = self.A, self.B
        Avv, Avl, All = A[:nv, :nv].tocsc(), A[:nv, nv:], A[nv:, nv:]
        Bv, Bl = B[:, :nv], B[:, nv:]
        d = Avv.diagonal()
        live = d > 0
        out = {'n': int(live.sum()), 'rows': self.nrow, 'dead': int((~live).sum())}
        idx = np.where(live)[0]
        Avv = Avv[idx][:, idx].tocsc()
        Bv = Bv[:, idx].toarray()
        Avl = Avl[idx].toarray()
        sc = 1 / np.sqrt(Avv.diagonal())
        D = sp.diags(sc)
        As = (D @ Avv @ D).tocsc()
        if not np.all(np.isfinite(As.data)):
            raise RuntimeError('matrix has %d non-finite entries' % int((~np.isfinite(As.data)).sum()))
        try:
            lu = spl.splu(As)
        except RuntimeError:
            e = np.linalg.eigvalsh(As.toarray())
            raise RuntimeError('singular: least scaled eigenvalues %s' % e[:6])
        Bs = Bv * sc[None, :]
        rn = np.sqrt((Bs * Bs).sum(1))          # each row scaled by its own size; a zero row stays zero
        rs = np.where(rn > 0, 1 / np.where(rn > 0, rn, 1), 0.0)
        out['zero_rows'] = int((rn == 0).sum())
        Bs = Bs * rs[:, None]
        Z = lu.solve(Bs.T.copy())
        S = Bs @ Z
        S = 0.5 * (S + S.T)
        ev, V = np.linalg.eigh(S)
        keep = ev > 1e-11 * ev[-1]
        out['null'] = int((~keep).sum())
        out['schur_min'] = float(ev[keep][0] / ev[-1])
        g = np.asarray(g, float)
        f1 = -(Avl @ g) * sc
        f2 = -(Bl @ g) * rs
        y = lu.solve(f1)
        rhs = Bs @ y - f2
        out['incons'] = float(np.linalg.norm(V[:, ~keep].T @ rhs) / (np.linalg.norm(rhs) + 1e-300))
        lam = V[:, keep] @ ((V[:, keep].T @ rhs) / ev[keep])
        u = lu.solve(f1 - Bs.T @ lam) * sc
        self.u = np.zeros(nv)
        self.u[idx] = u
        self.lam = lam
        Rr = Avl.T @ u + All @ g + Bl.T @ (lam * rs)
        out['F'] = (-Rr).tolist()
        out['div'] = float(np.abs((Bv @ u) * rs - f2).max())
        if eigs:
            Ad = As.toarray()
            e = np.linalg.eigvalsh(Ad)
            out['A_min'], out['A_max'] = float(e[0]), float(e[-1])
        return out

