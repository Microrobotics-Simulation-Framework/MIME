# b3.py: a 2-D cut-cell model with one level of hanging faces and motion. Own code of this seat.
# Parts reused from the earlier own model m.py (clip, quadrature, own-box candidates); the rest is new.
# Box [-2,2]^2, coarse lattice N x N of Q2 leaves, a set of coarse cells refined once (hanging nodes take the
# coarse edge's value). Bodies are convex: fluid where max_k f_k > 0 (f_k unit linear forms). Weight of a body:
# t(2-t), t = min(1, d/H), d = max_k f_k (H None: d itself). u = U psi + w v, psi = 1 - (weight of the moving body).
# Rows 1, x, y on every wet leaf, by parts. Steady Stokes, or backward Euler with the old field integrated on
# new zones cut by the old zones' lines. Face functions: forms 'bw', 'cell' (control), 'hull'.
import numpy as np
import scipy.linalg as sl

def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2

def clip(P, f):
    if len(P) == 0:
        return P
    v = f[0] + P[:, 0] * f[1] + P[:, 1] * f[2]
    out = []
    k = len(P)
    for i in range(k):
        j = (i + 1) % k
        if v[i] >= 0:
            out.append(P[i])
        if (v[i] > 0 and v[j] < 0) or (v[i] < 0 and v[j] > 0):
            t = v[i] / (v[i] - v[j])
            out.append(P[i] + t * (P[j] - P[i]))
    return np.array(out, dtype=float).reshape(-1, 2)

def area(P):
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2

def ok(P):
    return len(P) >= 3 and area(P) > 0

def clip1(iv, A, B):
    s0, s1 = iv
    v0, v1 = A + B * s0, A + B * s1
    if v0 < 0 and v1 < 0:
        return None
    if v0 >= 0 and v1 >= 0:
        return (s0, s1)
    sc = s0 + v0 / (v0 - v1) * (s1 - s0)
    r = (s0, sc) if v0 >= 0 else (sc, s1)
    return r if r[1] > r[0] else None

def q2(t):
    return [(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], [4 * t - 3, 4 - 8 * t, 4 * t - 1]

def box1d(x, a, l, x0, h, lo, hi):
    t = (x - a) / l
    deg = 2 - lo - hi
    if deg == 2:
        V = [(1 - t) ** 2, 2 * t * (1 - t), t * t]; D = [-2 * (1 - t) / l, 2 * (1 - 2 * t) / l, 2 * t / l]
    elif deg == 1:
        V = [1 - t, t]; D = [-np.ones_like(t) / l, np.ones_like(t) / l]
    else:
        V = [np.ones_like(t)]; D = [np.zeros_like(t)]
    fv = np.ones_like(t); fd = np.zeros_like(t)
    if lo:
        c = a + l - x0
        fd = fd * (x - x0) / c + fv / c; fv = fv * (x - x0) / c
    if hi:
        c = x0 + h - a
        fd = fd * (x0 + h - x) / c - fv / c; fv = fv * (x0 + h - x) / c
    return [v * fv for v in V], [d * fv + v * fd for v, d in zip(V, D)]

def polygon(verts):
    """unit outward forms of a convex polygon given counter-clockwise"""
    V = np.array(verts, dtype=float); F = []
    for k in range(len(V)):
        p, q = V[k], V[(k + 1) % len(V)]
        e = q - p; n = np.array([e[1], -e[0]]) / np.hypot(*e)
        F.append([-(n @ p), n[0], n[1]])
    return np.array(F)

def regular(cx, cy, r, k, ang):
    a = np.radians(ang) + 2 * np.pi * np.arange(k) / k
    return polygon(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))

def halfplane(theta, d):
    """fluid where d - cos x - sin y > 0"""
    th = np.radians(theta)
    return np.array([[d, -np.cos(th), -np.sin(th)]])

def wedge(apex, beta, a1, a2):
    b1 = np.radians(beta + a1); b2 = np.radians(beta - a2)
    n1 = (-np.sin(b1), np.cos(b1)); n2 = (np.sin(b2), -np.cos(b2))
    px, py = apex
    return np.array([[-(n1[0] * px + n1[1] * py), n1[0], n1[1]], [-(n2[0] * px + n2[1] * py), n2[0], n2[1]]])

class Bub:
    """4 tau (1 - tau) (1 - (2 n / reach)^2), tau over [p0, p0 + pl] along the face, |n| < reach / 2"""
    def __init__(s, o, c, p0, pl, reach):
        s.o, s.c, s.p0, s.pl, s.reach = o, c, p0, pl, reach
    def forms(s, side):
        f = np.zeros(3); f[0] = -(s.c + side * s.reach / 2); f[1 if s.o == 'v' else 2] = 1
        L = [f]
        for v in (s.p0, s.p0 + s.pl):
            g = np.zeros(3); g[0] = -v; g[2 if s.o == 'v' else 1] = 1; L.append(g)
        return L
    def ev(s, x, y):
        al, nn = (y, x - s.c) if s.o == 'v' else (x, y - s.c)
        tau = (al - s.p0) / s.pl
        ins = (tau >= 0) & (tau <= 1) & (np.abs(nn) <= s.reach / 2)
        prof = 4 * tau * (1 - tau); dprof = 4 * (1 - 2 * tau) / s.pl
        r = 1 - (2 * nn / s.reach) ** 2; dr = -8 * nn / s.reach ** 2
        g = np.where(ins, prof * r, 0); ga = np.where(ins, dprof * r, 0); gn = np.where(ins, prof * dr, 0)
        return (g, gn, ga) if s.o == 'v' else (g, ga, gn)

class Model:
    def __init__(s, N, bodies, refine=(), form=None, ng=8, src=(0, 0, 0, 0), frc=((0, 0, 0), (0, 0, 0)), mv=None, old=None, H=None, geo=False):
        s.N, s.form, s.old = N, form, old
        s.mv = None if mv is None else ([mv] if isinstance(mv, int) else list(mv))   # bodies that move together (the lift is 1 on all of them)
        s.geo = geo
        s.h = 4.0 / N
        s.H = s.h if H is None else H
        s.bodies = [dict(f=np.array(b['f'], dtype=float), H=(s.H if b.get('cap', True) else None)) for b in bodies]
        s.refine = set(refine)
        s.gx, s.gw = gauss01(ng)
        s.src, s.frc = src, frc
        s.build()

    # ---------- geometry
    def geom(s, key):
        lev, i, j = key
        hl = s.h / (1 << lev)
        return -2 + i * hl, -2 + j * hl, hl
    def node(s, key, a, b):
        lev, i, j = key
        m = 2 >> lev
        return (2 * m * i + m * a, 2 * m * j + m * b)
    def bnd(s, nd):
        return nd[0] in (0, 4 * s.N) or nd[1] in (0, 4 * s.N)
    def zones(s, P):
        Z = [(P, [])]
        for b in s.bodies:
            F, H = b['f'], b['H']; Z2 = []
            for P, fs in Z:
                for k in range(len(F)):
                    Q = clip(P, F[k])
                    for m in range(len(F)):
                        if m != k and len(Q): Q = clip(Q, F[k] - F[m])
                    if not ok(Q): continue
                    if H is None:
                        Z2.append((Q, fs + [(F[k], 0, H)]))
                    else:
                        g = F[k].copy(); g[0] -= H
                        Q1 = clip(Q, -g); Q2 = clip(Q, g)
                        if ok(Q1): Z2.append((Q1, fs + [(F[k], 1, H)]))
                        if ok(Q2): Z2.append((Q2, fs + [(F[k], 2, H)]))
            Z = Z2
        return Z
    def facebits(s, o, c, a0, L):
        def AB(f):
            return (f[0] + f[1] * c, f[2]) if o == 'v' else (f[0] + f[2] * c, f[1])
        I = [((a0, a0 + L), [])]
        for b in s.bodies:
            F, H = b['f'], b['H']; I2 = []
            for iv, fs in I:
                for k in range(len(F)):
                    r = clip1(iv, *AB(F[k]))
                    for m in range(len(F)):
                        if m != k and r: r = clip1(r, *AB(F[k] - F[m]))
                    if not r: continue
                    if H is None:
                        I2.append((r, fs + [(F[k], 0, H)]))
                    else:
                        g = F[k].copy(); g[0] -= H
                        A, B = AB(g)
                        r1 = clip1(r, -A, -B); r2 = clip1(r, A, B)
                        if r1: I2.append((r1, fs + [(F[k], 1, H)]))
                        if r2: I2.append((r2, fs + [(F[k], 2, H)]))
            I = I2
        I.sort(key=lambda e: e[0][0])
        bits = []
        for iv, fs in I:
            if bits and abs(bits[-1][1] - iv[0]) <= 1e-13 * L:
                bits[-1] = (bits[-1][0], iv[1])
            else:
                bits.append(iv)
        return I, bits
    def weight(s, fs, x, y):
        w = np.ones_like(x); wx = np.zeros_like(x); wy = np.zeros_like(x); m_ = np.ones_like(x); mx_ = np.zeros_like(x); my_ = np.zeros_like(x)
        for ib, (f, mode, H) in enumerate(fs):
            v = f[0] + f[1] * x + f[2] * y
            if mode == 0:
                a, ax, ay = v, f[1] + 0 * x, f[2] + 0 * x
            elif mode == 1:
                t = v / H; a = t * (2 - t); da = (2 - 2 * t) / H; ax, ay = da * f[1], da * f[2]
            else:
                a, ax, ay = np.ones_like(x), np.zeros_like(x), np.zeros_like(x)
            if s.mv is not None and ib in s.mv:
                mx_ = mx_ * a + m_ * ax; my_ = my_ * a + m_ * ay; m_ = m_ * a
            wx = wx * a + w * ax; wy = wy * a + w * ay; w = w * a
        return w, wx, wy, (1 - m_, -mx_, -my_)
    def pw(s, x, y):
        """pointwise weight and lift (any point)"""
        w = np.ones_like(x); ps = np.ones_like(x)
        for ib, b in enumerate(s.bodies):
            v = np.max(b['f'][:, 0][:, None] + np.outer(b['f'][:, 1], x) + np.outer(b['f'][:, 2], y), 0)
            if b['H'] is None: a = np.maximum(v, 0)
            else:
                t = np.clip(v / b['H'], 0, 1); a = t * (2 - t)
            if s.mv is not None and ib in s.mv: ps = ps * a
            w = w * a
        return w, 1 - ps
    def quad(s, P):
        xs, ys, ws = [], [], []
        gx, gw = s.gx, s.gw
        S, T = np.meshgrid(gx, gx, indexing='ij'); WS, WT = np.meshgrid(gw, gw, indexing='ij')
        for k in range(1, len(P) - 1):
            p0, p1, p2 = P[0], P[k], P[k + 1]
            e1, e2 = p1 - p0, p2 - p0
            det = e1[0] * e2[1] - e1[1] * e2[0]
            if not det > 0: continue
            xs.append((p0[0] + S * ((1 - T) * e1[0] + T * e2[0])).ravel())
            ys.append((p0[1] + S * ((1 - T) * e1[1] + T * e2[1])).ravel())
            ws.append((WS * WT * S * det).ravel())
        if not xs:
            z = np.zeros(0); return z, z, z
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

    # ---------- build
    def build(s):
        N, h = s.N, s.h
        keys = []
        for i in range(N):
            for j in range(N):
                if (i, j) in s.refine:
                    keys += [(1, 2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)]
                else:
                    keys.append((0, i, j))
        s.Z = {}
        for key in keys:
            x0, y0, hl = s.geom(key)
            P = np.array([[x0, y0], [x0 + hl, y0], [x0 + hl, y0 + hl], [x0, y0 + hl]])
            Z = s.zones(P)
            if Z: s.Z[key] = Z
        wet = s.Z
        # hanging nodes
        s.hang = {}
        c14, c34 = [q[0] for q in [q2(0.25)]][0], q2(0.75)[0]
        for (I, J) in s.refine:
            for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (I + di, J + dj)
                if not (0 <= nb[0] < N and 0 <= nb[1] < N) or nb in s.refine: continue
                if di:
                    xx = 4 * I + (4 if di > 0 else 0); ms = [(xx, 4 * J + 2 * k) for k in range(3)]
                    s.hang[(xx, 4 * J + 1)] = list(zip(ms, c14)); s.hang[(xx, 4 * J + 3)] = list(zip(ms, c34))
                else:
                    yy = 4 * J + (4 if dj > 0 else 0); ms = [(4 * I + 2 * k, yy) for k in range(3)]
                    s.hang[(4 * I + 1, yy)] = list(zip(ms, c14)); s.hang[(4 * I + 3, yy)] = list(zip(ms, c34))
        # which nodes are lattice unknowns
        cnt = {}; master = set()
        for key in wet:
            dep = set()
            for a in range(3):
                for b in range(3):
                    nd = s.node(key, a, b)
                    if nd in s.hang:
                        for m, _ in s.hang[nd]: dep.add(m); master.add(m)
                    else: dep.add(nd)
            for nd in dep: cnt[nd] = cnt.get(nd, 0) + 1
        s.funcs = []; s.nodeid = {}
        for nd in sorted(cnt):
            if not s.bnd(nd) and (cnt[nd] >= 2 or nd in master):
                s.nodeid[nd] = len(s.funcs); s.funcs.append(dict(kind='n', key=nd, comps=(0, 1)))
        # leaf-faces
        s.faces = {}; s.cfaces = {c: [] for c in wet}
        def leafs_at(I, J, side):   # leaves of coarse cell (I, J) touching its side ('E','W','N','S')
            if not (0 <= I < N and 0 <= J < N): return []
            if (I, J) not in s.refine: return [(0, I, J)]
            if side == 'E': return [(1, 2 * I + 1, 2 * J), (1, 2 * I + 1, 2 * J + 1)]
            if side == 'N': return [(1, 2 * I, 2 * J + 1), (1, 2 * I + 1, 2 * J + 1)]
        for key in sorted(wet):
            lev, i, j = key; x0, y0, hl = s.geom(key)
            for o in 'vh':
                if lev == 0:
                    nbs = leafs_at(i - 1, j, 'E') if o == 'v' else leafs_at(i, j - 1, 'N')
                else:
                    ni, nj = (i - 1, j) if o == 'v' else (i, j - 1)
                    if ni < 0 or nj < 0: nbs = []
                    elif (ni // 2, nj // 2) in s.refine: nbs = [(1, ni, nj)]
                    else: nbs = [(0, ni // 2, nj // 2)]
                for nb in nbs:
                    if nb not in wet: continue
                    xb, yb, hb = s.geom(nb)
                    L = min(hl, hb)
                    if o == 'v': c = x0; a0 = max(y0, yb)
                    else: c = y0; a0 = max(x0, xb)
                    I, bits = s.facebits(o, c, a0, L)
                    if not bits: continue
                    fk = (o, nb, key)
                    Iw = Iw2 = 0.0
                    for (u0, u1), fs in I:
                        al = u0 + (u1 - u0) * s.gx; cc = np.full_like(al, c)
                        x, y = (cc, al) if o == 'v' else (al, cc)
                        w = s.weight(fs, x, y)[0]
                        Iw += (u1 - u0) * (s.gw @ w); Iw2 += (u1 - u0) * (s.gw @ (w * w))
                    s.faces[fk] = dict(o=o, c=c, a0=a0, L=L, I=I, bits=bits, cm=nb, cp=key, lw=Iw * Iw / Iw2,
                                       wetlen=sum(b[1] - b[0] for b in bits), hanging=(hl != hb))
                    s.cfaces[nb].append((fk, +1)); s.cfaces[key].append((fk, -1))
        if s.geo: return
        # face functions
        s.cellbub = {c: [] for c in wet}
        if s.form:
            for fk, F in sorted(s.faces.items()):
                if s.form == 'bw': bb = Bub(F['o'], F['c'], F['a0'], F['L'], F['lw'])
                elif s.form == 'bn':
                    num = den = 0.0
                    for cc_ in (F['cm'], F['cp']):
                        for P, fs in wet[cc_]:
                            x, y, wq = s.quad(P)
                            if len(x) == 0: continue
                            w = s.weight(fs, x, y)[0]; nn = (x if F['o'] == 'v' else y) - F['c']
                            num += wq @ (w * nn * nn); den += wq @ w
                    F['rn'] = np.sqrt(num / den)
                    bb = Bub(F['o'], F['c'], F['a0'], F['L'], 1 / (1 / F['lw'] + 1 / (2 * F['rn'])))
                elif s.form == 'cell': bb = Bub(F['o'], F['c'], F['a0'], F['L'], F['L'])
                elif s.form == 'hull': bb = Bub(F['o'], F['c'], F['bits'][0][0], F['bits'][-1][1] - F['bits'][0][0], F['wetlen'])
                elif s.form == 'iv':
                    # one function for each wet interval: profile over the interval, reach from the interval's own integrals
                    for (b0, b1) in F['bits']:
                        Iw = Iw2 = 0.0
                        for (u0, u1), fs in F['I']:
                            if u0 < b0 - 1e-13 * F['L'] or u1 > b1 + 1e-13 * F['L']: continue
                            al = u0 + (u1 - u0) * s.gx; cc = np.full_like(al, F['c'])
                            x, y = (cc, al) if F['o'] == 'v' else (al, cc)
                            w = s.weight(fs, x, y)[0]
                            Iw += (u1 - u0) * (s.gw @ w); Iw2 += (u1 - u0) * (s.gw @ (w * w))
                        bb = Bub(F['o'], F['c'], b0, b1 - b0, Iw * Iw / Iw2)
                        fid = len(s.funcs)
                        s.funcs.append(dict(kind='b', key=fk, comps=((0,) if F['o'] == 'v' else (1,)), bub=bb))
                        s.cellbub[F['cm']].append((fid, bb, -1)); s.cellbub[F['cp']].append((fid, bb, +1))
                    continue
                else: raise ValueError(s.form)
                fid = len(s.funcs)
                s.funcs.append(dict(kind='b', key=fk, comps=((0,) if F['o'] == 'v' else (1,)), bub=bb))
                F['fid'] = fid
                s.cellbub[F['cm']].append((fid, bb, -1)); s.cellbub[F['cp']].append((fid, bb, +1))
        s.liftid = None
        if s.mv is not None:
            s.liftid = len(s.funcs); s.funcs.append(dict(kind='L', key=None, comps=(0, 1)))
        # leaves: node maps, boxes, own functions
        s.cell = {}
        for key in sorted(wet):
            x0, y0, hl = s.geom(key); Z = wet[key]
            pts = np.concatenate([P for P, _ in Z])
            ax, ay = pts[:, 0].min(), pts[:, 1].min(); lx, ly = pts[:, 0].max() - ax, pts[:, 1].max() - ay
            shared = np.zeros((3, 3), bool); nid = []; cols = {}
            T = []
            for a in range(3):
                for b in range(3):
                    nd = s.node(key, a, b); row = {}
                    if nd in s.hang:
                        shared[a, b] = True
                        for m, cf in s.hang[nd]:
                            if m in s.nodeid: row[s.nodeid[m]] = cf
                    elif s.bnd(nd): shared[a, b] = True
                    elif nd in s.nodeid:
                        shared[a, b] = True; row[s.nodeid[nd]] = 1.0
                    T.append(row)
                    for f in row: cols.setdefault(f, len(cols))
            nid = sorted(cols, key=cols.get)
            Tm = np.zeros((9, len(nid)))
            for r, row in enumerate(T):
                for f, cf in row.items(): Tm[r, cols[f]] = cf
            own = [(a, b) for a in range(3) for b in range(3) if not shared[a, b]]
            zx = (bool(shared[0, :].all()), bool(shared[2, :].all())); zy = (bool(shared[:, 0].all()), bool(shared[:, 2].all()))
            C = dict(x0=x0, y0=y0, h=hl, ax=ax, ay=ay, lx=lx, ly=ly, zx=zx, zy=zy, own=own, nid=nid, T=Tm)
            nf = (3 - sum(zx)) * (3 - sum(zy))
            Nmat = None
            if nf != len(own):
                pc = [(a, b) for a in range(3) for b in range(3) if shared[a, b]
                      and not ((a == 0 and zx[0]) or (a == 2 and zx[1]) or (b == 0 and zy[0]) or (b == 2 and zy[1]))]
                px = np.array([x0 + a * hl / 2 for a, b in pc]); py = np.array([y0 + b * hl / 2 for a, b in pc])
                vals = s.cand(C, px, py)[0]
                R = vals / np.sqrt((vals * vals).sum(1))[:, None]
                U_, sv, Vt = np.linalg.svd(R)
                N0 = Vt[len(pc):].T
                assert N0.shape[1] == len(own), (key, nf, len(own), len(pc))
                N0 = N0 - R.T @ np.linalg.solve(R @ R.T, R @ N0)
                Nmat = N0
            C['Nmat'] = Nmat; C['ownid'] = []
            for k in range(len(own)):
                C['ownid'].append(len(s.funcs)); s.funcs.append(dict(kind='o', key=(key, k), comps=(0, 1)))
            s.cell[key] = C
        s.unk = {}
        for fid, f in enumerate(s.funcs):
            for c in f['comps']: s.unk[(fid, c)] = len(s.unk)
        n = len(s.unk)
        s.pieces = sorted(wet)
        s.rowid = {(c, k): 3 * p + k for p, c in enumerate(s.pieces) for k in range(3)}
        m = len(s.rowid)
        s.K = np.zeros((n, n)); s.M = np.zeros((n, n)); s.B = np.zeros((m, n)); s.Bv = np.zeros((m, n))
        s.Fv = np.zeros(n); s.bo = np.zeros(n); s.g = np.zeros(m); s.area = {}; s.uo2 = 0.0
        for c in s.pieces:
            s.asm_cell(c)
        s.lift = [s.unk[(s.liftid, 0)], s.unk[(s.liftid, 1)]] if s.mv is not None else []
        nl = [k for k in range(n) if k not in s.lift]
        sc = np.abs(s.Bv).sum(0) + np.abs(s.B).sum(0)
        s.rowmis = float(np.abs(s.B[:, nl] - s.Bv[:, nl]).max() / max(np.abs(s.B[:, nl]).max(), 1e-300))
        s.B[:, s.lift] = s.Bv[:, s.lift]
        s.meansum = float(np.abs(s.B[0::3].sum(0)).max() / max(np.abs(s.B[0::3]).max(), 1e-300))

    def cand(s, C, x, y):
        VX, DX = box1d(x, C['ax'], C['lx'], C['x0'], C['h'], *C['zx'])
        VY, DY = box1d(y, C['ay'], C['ly'], C['y0'], C['h'], *C['zy'])
        V = np.stack([vx * vy for vx in VX for vy in VY], 1)
        GX = np.stack([dx * vy for dx in DX for vy in VY], 1)
        GY = np.stack([vx * dy for vx in VX for dy in DY], 1)
        return V, GX, GY

    def local(s, c, x, y, with_own=True):
        """ids and (value, d/dx, d/dy) of the leaf's scalar functions, without weight and lift"""
        C = s.cell[c]; h = C['h']
        NX, DNX = q2((x - C['x0']) / h); NY, DNY = q2((y - C['y0']) / h)
        V9 = np.stack([NX[a] * NY[b] for a in range(3) for b in range(3)], 1)
        X9 = np.stack([DNX[a] * NY[b] / h for a in range(3) for b in range(3)], 1)
        Y9 = np.stack([NX[a] * DNY[b] / h for a in range(3) for b in range(3)], 1)
        ids = list(C['nid']); V = [V9 @ C['T']]; GX = [X9 @ C['T']]; GY = [Y9 @ C['T']]
        for fid, bb, side in s.cellbub[c]:
            v, gx, gy = bb.ev(x, y)
            ids.append(fid); V.append(v[:, None]); GX.append(gx[:, None]); GY.append(gy[:, None])
        if with_own and C['own']:
            cv, cx, cy = s.cand(C, x, y)
            if C['Nmat'] is not None:
                cv, cx, cy = cv @ C['Nmat'], cx @ C['Nmat'], cy @ C['Nmat']
            V.append(cv); GX.append(cx); GY.append(cy); ids = ids + C['ownid']
        return ids, np.concatenate(V, 1), np.concatenate(GX, 1), np.concatenate(GY, 1)

    def wloc(s, c, fs, x, y, with_own=True):
        """weighted functions; order: nodes, face functions, lift, own"""
        ids, V, GX, GY = s.local(c, x, y, with_own)
        w, wx, wy, ps = s.weight(fs, x, y)
        Fq = V * w[:, None]; FX = V * wx[:, None] + GX * w[:, None]; FY = V * wy[:, None] + GY * w[:, None]
        if s.mv is not None:
            k = len(ids) - (len(s.cell[c]['ownid']) if with_own else 0)
            ids = ids[:k] + [s.liftid] + ids[k:]
            Fq = np.insert(Fq, k, ps[0], 1); FX = np.insert(FX, k, ps[1], 1); FY = np.insert(FY, k, ps[2], 1)
        return ids, Fq, FX, FY

    def field_in(s, c, x, y):
        """the solved velocity at points of leaf c (wet or not)"""
        w, ps = s.pw(x, y)
        ux = s.U[0] * ps; uy = s.U[1] * ps
        if c in s.cell:
            ids, V, _, _ = s.local(c, x, y)
            cx = np.array([s.x[s.unk[(f, 0)]] if (f, 0) in s.unk else 0.0 for f in ids])
            cy = np.array([s.x[s.unk[(f, 1)]] if (f, 1) in s.unk else 0.0 for f in ids])
            ux = ux + w * (V @ cx); uy = uy + w * (V @ cy)
        return ux, uy
    def field(s, x, y):
        ux = np.zeros_like(x); uy = np.zeros_like(x)
        ci = np.minimum(((x + 2) / s.h).astype(int), s.N - 1); cj = np.minimum(((y + 2) / s.h).astype(int), s.N - 1)
        for I, J in set(zip(ci.tolist(), cj.tolist())):
            m = (ci == I) & (cj == J)
            if (I, J) in s.refine:
                hf = s.h / 2
                fi = np.minimum(((x[m] + 2) / hf).astype(int), 2 * s.N - 1); fj = np.minimum(((y[m] + 2) / hf).astype(int), 2 * s.N - 1)
                idx = np.where(m)[0]
                for i2, j2 in set(zip(fi.tolist(), fj.tolist())):
                    mm = idx[(fi == i2) & (fj == j2)]
                    ux[mm], uy[mm] = s.field_in((1, i2, j2), x[mm], y[mm])
            else:
                ux[m], uy[m] = s.field_in((0, I, J), x[m], y[m])
        return ux, uy

    def oldforms(s, c):
        o = s.old; L = []
        for b in o.bodies:
            F, H = b['f'], b['H']
            for k in range(len(F)):
                L.append(F[k])
                if H is not None:
                    g = F[k].copy(); g[0] -= H; L.append(g)
                for m in range(k):
                    L.append(F[k] - F[m])
        for fid, bb, side in o.cellbub.get(c, []):
            L += bb.forms(side)
        return L

    def asm_cell(s, c):
        C = s.cell[c]
        Z = s.Z[c]
        forms = []
        for fid, bb, side in s.cellbub[c]:
            forms += bb.forms(side)
        if s.old is not None: forms += s.oldforms(c)
        for f in forms:
            Z2 = []
            for P, fs in Z:
                for ff in (f, -f):
                    Q = clip(P, ff)
                    if ok(Q): Z2.append((Q, fs))
            Z = Z2
        A = None
        for P, fs in Z:
            x, y, wq = s.quad(P)
            if len(x) == 0: continue
            ids, Fq, FX, FY = s.wloc(c, fs, x, y)
            if A is None:
                na = len(ids); z = lambda *sh: np.zeros(sh)
                A = dict(Mxx=z(na, na), Mxy=z(na, na), Myy=z(na, na), M00=z(na, na), I0=z(na), DX=z(na), DY=z(na), XDX=z(na), XDY=z(na),
                         YDX=z(na), YDY=z(na), Fx=z(na), Fy=z(na), bx=z(na), by=z(na), A=0.0, Ax=0.0, Ay=0.0, G0=0.0, Gx=0.0, Gy=0.0)
            A['Mxx'] += FX.T @ (FX * wq[:, None]); A['Mxy'] += FX.T @ (FY * wq[:, None]); A['Myy'] += FY.T @ (FY * wq[:, None])
            A['M00'] += Fq.T @ (Fq * wq[:, None])
            A['I0'] += wq @ Fq; A['DX'] += wq @ FX; A['DY'] += wq @ FY
            tx, ty = (x - C['ax']) / C['lx'], (y - C['ay']) / C['ly']
            A['XDX'] += (wq * tx) @ FX; A['XDY'] += (wq * tx) @ FY; A['YDX'] += (wq * ty) @ FX; A['YDY'] += (wq * ty) @ FY
            f1, f2 = s.frc
            A['Fx'] += (wq * (f1[0] + f1[1] * x + f1[2] * y)) @ Fq; A['Fy'] += (wq * (f2[0] + f2[1] * x + f2[2] * y)) @ Fq
            if s.old is not None:
                uox, uoy = s.old.field_in(c, x, y)
                A['bx'] += (wq * uox) @ Fq; A['by'] += (wq * uoy) @ Fq; s.uo2 += wq @ (uox * uox + uoy * uoy)
            sv = s.src[0] + s.src[1] * x + s.src[2] * y + s.src[3] * x * y
            A['A'] += wq.sum(); A['Ax'] += wq @ tx; A['Ay'] += wq @ ty
            A['G0'] += wq @ sv; A['Gx'] += wq @ (sv * tx); A['Gy'] += wq @ (sv * ty)
        C['ids'] = ids; na = len(ids)
        mx, my = A['Ax'] / A['A'], A['Ay'] / A['A']
        C['m'] = (mx, my); s.area[c] = A['A']
        idx = {cp: np.array([s.unk.get((ids[a], cp), -1) for a in range(na)]) for cp in (0, 1)}
        M = {(0, 0): A['Mxx'], (0, 1): A['Mxy'], (1, 0): A['Mxy'].T, (1, 1): A['Myy']}
        lap = A['Mxx'] + A['Myy']
        for cc in (0, 1):
            ra = idx[cc] >= 0
            s.M[np.ix_(idx[cc][ra], idx[cc][ra])] += A['M00'][np.ix_(ra, ra)]
            for dd in (0, 1):
                blk = M[(dd, cc)] + (lap if cc == dd else 0)
                rb = idx[dd] >= 0
                s.K[np.ix_(idx[cc][ra], idx[dd][rb])] += blk[np.ix_(ra, rb)]
        for cc, kf, kb in ((0, 'Fx', 'bx'), (1, 'Fy', 'by')):
            ra = idx[cc] >= 0
            np.add.at(s.Fv, idx[cc][ra], A[kf][ra]); np.add.at(s.bo, idx[cc][ra], A[kb][ra])
        r0, r1, r2 = s.rowid[(c, 0)], s.rowid[(c, 1)], s.rowid[(c, 2)]
        s.g[r0] = A['G0']; s.g[r1] = A['Gx'] - mx * A['G0']; s.g[r2] = A['Gy'] - my * A['G0']
        B, Bv = s.B, s.Bv
        ra = idx[0] >= 0; i0 = idx[0][ra]
        B[r1, i0] -= A['I0'][ra] / C['lx']
        Bv[r0, i0] += A['DX'][ra]; Bv[r1, i0] += (A['XDX'] - mx * A['DX'])[ra]; Bv[r2, i0] += (A['YDX'] - my * A['DX'])[ra]
        ra = idx[1] >= 0; i1 = idx[1][ra]
        B[r2, i1] -= A['I0'][ra] / C['ly']
        Bv[r0, i1] += A['DY'][ra]; Bv[r1, i1] += (A['XDY'] - mx * A['DY'])[ra]; Bv[r2, i1] += (A['YDY'] - my * A['DY'])[ra]
        for fk, sign in s.cfaces[c]:
            F = s.faces[fk]; o = F['o']; comp = 0 if o == 'v' else 1
            J0 = np.zeros(na); Jx = np.zeros(na); Jy = np.zeros(na)
            for (u0, u1), fs in F['I']:
                cuts = [u0, u1]
                if s.form in ('hull', 'iv'):
                    for fid, bb, side in s.cellbub[c]:
                        if bb.o == o and bb.c == F['c']:
                            cuts += [v for v in (bb.p0, bb.p0 + bb.pl) if u0 < v < u1]
                cuts = sorted(set(cuts))
                for v0, v1 in zip(cuts[:-1], cuts[1:]):
                    al = v0 + (v1 - v0) * s.gx; wq = (v1 - v0) * s.gw
                    cc_ = np.full_like(al, F['c'])
                    x, y = (cc_, al) if o == 'v' else (al, cc_)
                    ids2, Fq, _, _ = s.wloc(c, fs, x, y, with_own=False)
                    Fq = Fq * wq[:, None]; k = len(ids2)
                    J0[:k] += Fq.sum(0); Jx[:k] += ((x - C['ax']) / C['lx']) @ Fq; Jy[:k] += ((y - C['ay']) / C['ly']) @ Fq
            ra = idx[comp] >= 0; ii = idx[comp][ra]
            B[r0, ii] += sign * J0[ra]
            B[r1, ii] += sign * (Jx[ra] - mx * J0[ra])
            B[r2, ii] += sign * (Jy[ra] - my * J0[ra])

    # ---------- solve
    def solve(s, U=(0.0, 0.0), dt=None, diag=False):
        n = len(s.unk); U = np.array(U, dtype=float); s.U = U
        A = s.K + (s.M / dt if dt else 0)
        L = s.lift
        f = np.array([k for k in range(n) if s.K[k, k] > 0 and k not in L], dtype=int)
        sc = 1 / np.sqrt(np.diag(A)[f])
        Aff = A[np.ix_(f, f)] * np.outer(sc, sc)
        big = max(s.pieces, key=lambda c: s.area[c])
        rk = [r for r in range(len(s.rowid)) if r != s.rowid[(big, 0)]]
        rhs = s.Fv[f] + (s.bo[f] / dt if dt else 0)
        gk = s.g[rk].copy()
        if L:
            rhs = rhs - A[np.ix_(f, L)] @ U; gk = gk - s.B[np.ix_(rk, L)] @ U
        rhs = rhs * sc
        Bf = s.B[np.ix_(rk, f)] * sc
        cf = sl.cho_factor(Aff, lower=True)
        u0 = sl.cho_solve(cf, rhs); KiBt = sl.cho_solve(cf, Bf.T.copy())
        S = Bf @ KiBt; ds = 1 / np.sqrt(np.diag(S))
        Ss = S * np.outer(ds, ds)
        lam = ds * sl.cho_solve(sl.cho_factor(Ss, lower=True), ds * (Bf @ u0 - gk))
        v = u0 - KiBt @ lam
        x = np.zeros(n); x[f] = v * sc
        if L: x[L] = U
        s.x = x; s.lam = lam; s.rk = rk
        if dt: s.du2 = float(x @ s.M @ x - 2 * s.bo @ x + s.uo2)
        out = dict(E=float(s.Fv @ x), diss=float(x @ s.K @ x), KE=float(0.5 * x @ s.M @ x), n=len(f), m=len(rk),
                   rowres=float(np.abs(s.B[rk] @ x - s.g[rk]).max()))
        if L:
            R = A[L] @ x + s.B[np.ix_(rk, L)].T @ lam - s.Fv[L] - (s.bo[L] / dt if dt else 0)
            out['R'] = R.tolist()
        if diag:
            ev = np.linalg.eigvalsh(Aff); out['condA'] = float(ev[-1] / ev[0])
            es = np.linalg.eigvalsh(Ss); out['condS'] = float(es[-1] / es[0])
            Bn = Bf / np.sqrt((Bf * Bf).sum(1))[:, None]
            en = np.linalg.eigvalsh(Bn @ sl.cho_solve(cf, Bn.T.copy()))
            out['rowval'] = float(np.sqrt(en[0])); out['rowarg'] = None
            ee, vv = np.linalg.eigh(Bn @ sl.cho_solve(cf, Bn.T.copy()))
            r = rk[int(np.argmax(np.abs(vv[:, 0])))]
            out['rowarg'] = [str(s.pieces[r // 3]), r % 3, float(s.area[s.pieces[r // 3]])]
        return out
