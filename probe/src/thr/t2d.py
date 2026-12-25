"""Poses with a narrow gap between convex bodies, on the 2-D cut-cell model bf.py, and the discrete system at rest:
unknowns kept, root D of the energy (cell by cell), raw rows B (mean, x, y a leaf), wet joins, data."""
import numpy as np
import bf

R2 = np.sqrt(2.0)


def disc(c, R, m=32, rot=0.5):
    a = 2 * np.pi * (np.arange(m) + rot) / m
    return bf.polybody(c, a, np.full(m, R * np.cos(np.pi / m)))


def forms(apex, normals):
    n = np.asarray(normals, float)
    return (-(n @ np.asarray(apex, float)), n)


def wedge(apex, direction, half):
    """convex wedge with its tip at apex, opening towards 'direction' (angle), half opening 'half'"""
    a1, a2 = direction + half + np.pi / 2, direction - half - np.pi / 2
    return forms(apex, [(np.cos(a1), np.sin(a1)), (np.cos(a2), np.sin(a2))])


def cutline(body, ax, val):
    """interval of the line x_ax = val inside the body, along the other axis"""
    f0, n = body
    c = f0 + n[:, ax] * val
    s = n[:, 1 - ax]
    lo = max([-ci / si for ci, si in zip(c, s) if si < 0], default=-np.inf)
    hi = min([-ci / si for ci, si in zip(c, s) if si > 0], default=np.inf)
    return lo, hi


def shift(body, d):
    f0, n = body
    return (f0 - n @ np.asarray(d, float), n)


def place(body, ax, val, end, at):
    """move the body along the line x_ax = val so that its end there (0 low, 1 high) sits at 'at'"""
    for _ in range(3):
        d = np.zeros(2)
        d[1 - ax] = at - cutline(body, ax, val)[end]
        body = shift(body, d)
    return body


def pose(kind, l, where='face'):
    """bodies, regions refined, the gap line (axis, value), the gap centre along it"""
    regs = ()
    ax, val, s0 = 1, 4.0, 4.45
    if where == 'cell':
        val = 4.37
    if where == 'end':
        s0 = 4.0 + 0.7 * l
    if where == 'vertex':
        s0 = 4.0 - 0.2 * l
    if kind in ('dd', 'tt'):
        if where == 'hang':
            regs = ((3, 4, 6, 6),); s0 = 4.27
        if where == 'fine':
            regs = ((3, 3, 6, 5),); s0 = 4.27
        if kind == 'dd':
            A, B = disc((1.6, val), 2.9), disc((7.3, val), 2.9)
        else:
            A, B = wedge((4, val), np.pi, np.pi / 18), wedge((5, val), 0.0, np.pi / 18)
        bodies = [place(A, ax, val, 1, s0 - l / 2), place(B, ax, val, 0, s0 + l / 2)]
        gaps = [(s0, l)]
    elif kind in ('plate', 'plate1'):
        # a plate stands in the opening between two discs: one face is cut in two gaps, l and l (plate) or l and 0.2 (plate1)
        if where == 'hang':
            regs = ((3, 4, 6, 6),)
        l2 = l if kind == 'plate' else 0.2 if where == 'face' else 0.08
        a, t = (4.2, 0.25) if where == 'face' else (4.13, 0.12)
        P = forms((a + l + t / 2, val), [(1, 0.02), (-1, 0.01), (0, 1), (0, -1)]); P = (P[0] - np.array([t / 2, t / 2, 0.31, 0.27]), P[1])
        P = place(P, ax, val, 0, a + l); c = cutline(P, ax, val)[1]
        bodies = [P, place(disc((1.6, val), 2.9), ax, val, 1, a), place(disc((7.3, val), 2.9), ax, val, 0, c + l2)]
        gaps = [(a + l / 2, l), (c + l2 / 2, l2)]
    elif kind in ('dw', 'cw'):
        ax, val = 0, 4.0 if where != 'cell' else 4.37
        yw = 1.3 if where not in ('end',) else 1.0
        if where == 'hang':
            regs = ((4, 1, 6, 3),)
        if where == 'fine':
            regs = ((3, 1, 5, 3),)
        t = np.radians(3.0)
        W = forms((val, yw), [(np.sin(t), np.cos(t))])
        A = disc((val, 4.8), 3.5) if kind == 'dw' else wedge((val, 2.0), np.pi / 2 + 0.17, np.pi / 4)
        bodies = [W, place(A, ax, val, 0, yw + l)]
        gaps = [(yw + l / 2, l)]
    elif kind == 'fr':
        # fresh poses drawn from a seed: 0,1 disc-disc, 2 disc-wall, 3 corner-wall; the gap anywhere on a face (0.1 from its ends)
        g = np.random.default_rng(9100 + int(where)); w = int(where) % 4; t = np.radians(g.uniform(-8, 8))
        s0 = g.integers(3, 5) + g.uniform(0.1, 0.9)
        if g.random() < 0.4:
            regs = ((3, 3, 6, 5),) if g.random() < 0.5 else ((3, 4, 6, 6),)
        if w < 2:
            r1, r2 = g.uniform(1.0, 3.2, 2)
            bodies = [place(disc((s0 - r1, val), r1), ax, val, 1, s0 - l / 2), place(disc((s0 + r2, val), r2), ax, val, 0, s0 + l / 2)]; gaps = [(s0, l)]
        else:
            ax = 0; s0 -= 2; regs = tuple((b, a, d, c) for a, b, c, d in ()) if not regs else ((3, 1, 5, 3),)
            W = forms((val, s0), [(np.sin(t), np.cos(t))]); r1 = g.uniform(1.5, 3.4)
            A = disc((val, s0 + r1), r1) if w == 2 else wedge((val, s0 + 0.5), np.pi / 2 + g.uniform(-.3, .3), g.uniform(.4, 1.0))
            bodies = [W, place(A, ax, val, 0, s0 + l)]; gaps = [(s0 + l / 2, l)]
    elif kind in ('two', 'twoopen'):
        if where == 'hang':
            regs = ((1, 4, 7, 6),)
        l2 = l if kind == 'two' else 0.3
        M = disc((4.0, val), 1.7)
        a, b = cutline(M, ax, val)
        bodies = [M, place(disc((-0.9, val), 2.6), ax, val, 1, a - l), place(disc((8.9, val), 2.6), ax, val, 0, b + l2)]
        gaps = [(a - l / 2, l), (b + l2 / 2, l2)]
    else:
        raise ValueError(kind)
    return bodies, regs, (ax, val), gaps


def loadfield(X, Y):
    return np.stack([np.sin(np.pi * Y / 4 + 0.3) * np.cos(np.pi * X / 5), np.cos(np.pi * X / 4 + 0.1) * np.sin(np.pi * Y / 3)])


class System:
    """discrete problem: least of |D v|^2 / 2 - F v with B v = g"""

    def __init__(s, mesh, bodies, form, line=None, quad=None, rr=0.0, mu=1.0, ng=8):
        quad = quad or bf.Quad(ng)
        s.mesh, s.form = mesh, form
        p = s.pose = bf.Pose(mesh, bodies, mesh.H, form)
        S = s.S = bf.Sys.__new__(bf.Sys)
        S.p, S.quad, S.M = p, quad, mesh
        nd = s.nd = 2 * p.ns
        s.wet = np.where(p.wet)[0]
        s.row = {int(n): i for i, n in enumerate(s.wet)}
        nl = s.nl = len(s.wet)
        ok = np.ones(nd, bool)
        bx = np.where(mesh.boxn)[0]
        ok[2 * bx] = ok[2 * bx + 1] = False
        for k, c in enumerate(p.bubcomp):
            ok[2 * (p.b0 + k) + 1 - c] = False
        blocks, B, F = [], np.zeros((3 * nl, nd)), np.zeros((nd, 1))
        s.area = np.zeros(nl)
        s.mass = []
        for i, n in enumerate(s.wet):
            E = S.element(n, {}, loadfield)
            T, ids = p.gather(n)
            did = (2 * ids[:, None] + np.arange(2)).ravel()
            Dx, V, wq = s.leafroot(n)
            nf = V.shape[1]
            W = np.kron(T, np.eye(2))                                  # local (b, c) from global
            A = np.sqrt(mu) * Dx @ W
            if rr:
                A = np.vstack([A, np.sqrt(rr) * np.kron(V, np.eye(2)) @ W])
            c = np.linalg.norm(A, axis=0); c[c == 0] = 1
            A = np.linalg.qr(A / c, mode='r') * c
            blocks.append((i, did, A))
            Dg = np.einsum('rac,ab->rbc', E['D'], T).reshape(3, -1)
            np.add.at(B, (np.repeat(3 * i + np.arange(3), len(did)), np.tile(did, 3)), Dg.ravel())
            np.add.at(F[:, 0], did, (T.T @ E['F']).ravel())
            s.area[i] = E['area']
        if 'v' in form:                                           # the vanishing strength: (1 / phi - 1) times each face function's own energy, half on each leaf
            own = np.zeros(nd)
            for i, did, A in blocks:
                np.add.at(own, did, (A * A).sum(0))
            for k, f in enumerate(p.bubface):
                j = 2 * (p.b0 + k) + p.bubcomp[k]
                for c in mesh.faces[f][4:6]:
                    blocks.append((s.row[int(c)], np.array([j]), np.array([[np.sqrt(own[j] * max(1 / p.phi[k] - 1, 0) / 2)]])))
        d = np.zeros(nd)
        for i, did, A in blocks:
            np.add.at(d, did, (A * A).sum(0))
        keep = s.keep = np.where(ok & (d > 0))[0]
        s.pos = -np.ones(nd, int); s.pos[keep] = np.arange(len(keep))
        s.n = len(keep); s.d = d[keep]
        rows, cell = [], []
        for i, did, A in blocks:
            q = s.pos[did]; g = q >= 0
            a = np.zeros((len(A), s.n)); np.add.at(a.T, q[g], A[:, g].T)
            rows.append(a); cell += [i] * len(A)
        s.D, s.cell = np.concatenate(rows), np.array(cell)
        s.B, s.F = B[:, keep], F[keep, 0]
        # own functions: support in one leaf, no entry in a mean row
        s.own = [np.zeros(0, int)] * nl
        cnt = np.zeros(mesh.nn, int)
        for n in s.wet:
            cnt[mesh.Tid[n]] += 1
        for i, n in enumerate(s.wet):
            if n in p.own:
                g = p.own[n]['ids']
            else:
                g = np.array([k for k in mesh.Tid[n] if cnt[k] == 1 and not mesh.boxn[k] and not mesh.surf[k]], int)
            q = s.pos[(2 * g[:, None] + np.arange(2)).ravel().astype(int)] if len(g) else np.zeros(0, int)
            s.own[i] = q[q >= 0]
            s.B[::3, s.own[i]] = 0.0
        # joins: wet leaf-faces; the face functions
        # one record: with face functions a face is wet if and only if its function has flux and energy (both are exactly 0 or not)
        s.join, s.wl, s.nocarrier = [], [], 0
        car = {}
        for k, f in enumerate(p.bubface):
            j = s.pos[2 * (p.b0 + k) + p.bubcomp[k]]
            car[f] = car.get(f, False) or (j >= 0 and abs(s.B[::3, j]).max() > 0)
        for f in list(car):
            if not car[f]:
                p.fd[f] = None; s.nocarrier += 1
        for f, fd in enumerate(p.fd):
            if fd is None:
                continue
            o, pos, st, L, cm, cp, hang = mesh.faces[f]
            if int(cm) in s.row and int(cp) in s.row:
                s.join.append((s.row[int(cm)], s.row[int(cp)])); s.wl.append(fd['l'])
        s.bw = [(s.pos[2 * (p.b0 + k) + p.bubcomp[k]], s.row[int(mesh.faces[f][4])], s.row[int(mesh.faces[f][5])]) for k, f in enumerate(p.bubface) if car[f] and s.pos[2 * (p.b0 + k) + p.bubcomp[k]] >= 0]
        x = np.array([(mesh.i0[n] + mesh.m[n]) * mesh.q for n in s.wet])
        s.cen, s.line = x, line

    def leafroot(s, n):
        S, p, M = s.S, s.pose, s.mesh
        h = M.hc[n]
        Z = p.geo[n] if not p.far[n] else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
        Z = bf.split(Z, p.blines(n))
        x, y, wq, ix = S.quad.pts(Z)
        w, wx, wy = bf.weight(Z, ix, x, y)
        V, GX, GY = p.local(n, x, y)
        sq = np.sqrt(wq)[:, None]
        Fv = V * w[:, None] * sq
        Fx = (V * wx[:, None] + GX * w[:, None]) * sq
        Fy = (V * wy[:, None] + GY * w[:, None]) * sq
        O = np.zeros_like(Fx)
        A = np.stack([np.concatenate([R2 * Fx, O, Fy]), np.concatenate([O, R2 * Fy, Fx])], 2)
        return A.reshape(len(A), -1), Fv, wq

    def faceflux(s):
        """Phi: flux of every unknown through every wet leaf-face, once a face; mean rows = signed sums of its rows"""
        p, M = s.pose, s.mesh; out, k = np.zeros((len(s.join), s.nd)), 0
        for f, fd in enumerate(p.fd):
            if fd is None:
                continue
            o, pos, st, L, cm, cp, hang = M.faces[f]
            if not (int(cm) in s.row and int(cp) in s.row):
                continue
            n = cm if M.hc[cm] <= M.hc[cp] else cp
            ax = 0 if o == 'v' else 1
            xf = (pos - M.i0[n, ax]) * M.q; off = (st - M.i0[n, 1 - ax]) * M.q
            T, ids = p.gather(n)
            for a, b, tf in p.segs(f):
                al = a + (b - a) * s.S.quad.gx; ww = (b - a) * s.S.quad.gw
                for A, S in tf:
                    t = A + S * al; ww = ww * t * (2 - t)
                X, Y = (np.full_like(al, xf), al + off) if o == 'v' else (al + off, np.full_like(al, xf))
                np.add.at(out[k], 2 * ids + ax, (ww @ p.local(n, X, Y, own=False)[0]) @ T)
            k += 1
        return out[:, s.keep], np.array(s.join)

    def sets(s):
        par = list(range(s.nl))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for a, b in s.join:
            par[find(a)] = find(b)
        r = [find(i) for i in range(s.nl)]
        u = sorted(set(r))
        return np.array([u.index(x) for x in r])

    def side(s):
        ax, val = s.line
        x = s.cen[:, ax]
        return np.where(x < val - 1, -1, np.where(x > val + 1, 1, 0))

    def data(s, kind, seed=3):
        g = np.zeros(3 * s.nl); F = np.zeros(s.n)
        if kind == 'flux':
            sd = s.side()
            for k in (-1, 1):
                a = np.where(sd == k, s.area, 0); g[::3] += k * a / a.sum()
        elif kind == 'load':
            F = s.F.copy()
        else:
            g = s.B @ (np.random.default_rng(seed).standard_normal(s.n) / np.sqrt(s.d))
        return F, g
