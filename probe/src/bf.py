"""2-D cut-cell unsteady Stokes on a nested quadtree of Q2 leaves with hanging nodes and optional face functions.

u = U psi + w v.  psi: coarse lattice function (1 inside, 0 on the box).  w = product over convex polygons of t(2-t),
t = min(1, distance/delta).  v: Q2 on every leaf, own functions of cut cells written in the piece's box, plus one
function on every wet leaf-face (forms A, B; see bub_eval).  Three rows (1, x, y by parts) on every wet leaf.
Backward Euler; the old field is a load integrated exactly on (new zone) x (old zone) polygons."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def q2(t):
    return (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1),
            np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1))


def clipf(P, f):
    """convex polygon P cut by f >= 0; crossings interpolated from the end nearer the line"""
    v = f[0] + P[:, 0] * f[1] + P[:, 1] * f[2]
    if v.min() >= 0:
        return P
    if v.max() <= 0:
        return None
    out = []
    k = len(P)
    for i in range(k):
        j = (i + 1) % k
        if v[i] >= 0:
            out.append(P[i])
        if (v[i] > 0 and v[j] < 0) or (v[i] < 0 and v[j] > 0):
            a, b = (i, j) if abs(v[i]) <= abs(v[j]) else (j, i)
            out.append(P[a] + (v[a] / (v[a] - v[b])) * (P[b] - P[a]))
    if len(out) < 3:
        return None
    return np.array(out)


def box1d(x, a, l, h, lo, hi):
    """1-D box functions: Bernstein of degree 2-lo-hi in t=(x-a)/l times the zero-face factors (cell [0,h])"""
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
        c = a + l; fd = fd * x / c + fv / c; fv = fv * x / c
    if hi:
        c = h - a; fd = fd * (h - x) / c - fv / c; fv = fv * (h - x) / c
    return [v * fv for v in V], [d * fv + v * fd for v, d in zip(V, D)]


class Mesh:
    """nx x ny coarse cells of size H; regs[k] = (i0, j0, i1, j1): level-k cells refined into level k+1"""
    def __init__(s, nx, ny, regs=(), H=1.0):
        s.nx, s.ny, s.H, s.regs = nx, ny, H, [tuple(r) for r in regs]
        K = s.K = len(regs)
        s.q = H / 2 ** (K + 1)
        s.leaves, s.id = [], {}
        for k in range(K + 1):
            if k == 0:
                rng = (0, 0, nx, ny)
            else:
                r = s.regs[k - 1]; rng = (2 * r[0], 2 * r[1], 2 * r[2], 2 * r[3])
            for i in range(rng[0], rng[2]):
                for j in range(rng[1], rng[3]):
                    if k < K:
                        r = s.regs[k]
                        if r[0] <= i < r[2] and r[1] <= j < r[3]:
                            continue
                    s.id[(k, i, j)] = len(s.leaves); s.leaves.append((k, i, j))
        s.nl = len(s.leaves)
        s.lev = np.array([c[0] for c in s.leaves])
        s.hc = H / 2.0 ** s.lev
        s.m = 2 ** (K - s.lev)                                                     # half step of the leaf in units of q
        s.i0 = np.array([[2 * i * s.m[n], 2 * j * s.m[n]] for n, (k, i, j) in enumerate(s.leaves)])   # corner, units q
        # nodes and gather
        s.nid = {}
        gat = []
        surf = set()
        s.hangloc = np.zeros((s.nl, 9), bool)
        for n, (k, i, j) in enumerate(s.leaves):
            m = int(s.m[n]); X0, Y0 = int(s.i0[n, 0]), int(s.i0[n, 1])
            g = [{(X0 + a * m, Y0 + b * m): 1.0} for b in range(3) for a in range(3)]   # local = a + 3 b
            if k > 0:
                for (di, dj) in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    c = (k - 1, (i + di) >> 1, (j + dj) >> 1)
                    if (k, i + di, j + dj) in s.id or c not in s.id:
                        continue
                    M = 2 * m
                    if di:
                        a = 0 if di < 0 else 2; X = X0 + a * m; Ys = (j >> 1) * 2 * M
                        for b in range(3):
                            t = (Y0 + b * m - Ys) / (2.0 * M); W = q2(np.array(t))[0]
                            g[a + 3 * b] = {(X, Ys + r * M): float(W[r]) for r in range(3) if W[r] != 0}
                            s.hangloc[n, a + 3 * b] = True
                    else:
                        b = 0 if dj < 0 else 2; Y = Y0 + b * m; Xs = (i >> 1) * 2 * M
                        for a in range(3):
                            t = (X0 + a * m - Xs) / (2.0 * M); W = q2(np.array(t))[0]
                            g[a + 3 * b] = {(Xs + r * M, Y): float(W[r]) for r in range(3) if W[r] != 0}
                            s.hangloc[n, a + 3 * b] = True
            for a in range(9):
                if s.hangloc[n, a]:
                    surf.update(g[a].keys())
            gat.append(g)
        for g in gat:
            for d in g:
                for key in d:
                    s.nid.setdefault(key, len(s.nid))
        s.nn = len(s.nid)
        s.xy = np.zeros((s.nn, 2), int)
        for key, v in s.nid.items():
            s.xy[v] = key
        BX, BY = nx * 2 ** (K + 1), ny * 2 ** (K + 1)
        s.boxn = (s.xy[:, 0] == 0) | (s.xy[:, 0] == BX) | (s.xy[:, 1] == 0) | (s.xy[:, 1] == BY)
        s.surf = np.zeros(s.nn, bool)
        for key in surf:
            s.surf[s.nid[key]] = True
        s.T, s.Tid, s.simple = [], [], []
        for g in gat:
            ids = []
            for d in g:
                for key in d:
                    if s.nid[key] not in ids:
                        ids.append(s.nid[key])
            T = np.zeros((9, len(ids)))
            for a, d in enumerate(g):
                for key, w in d.items():
                    T[a, ids.index(s.nid[key])] = w
            s.T.append(T); s.Tid.append(np.array(ids))
        # psi: coarse-lattice Q2 function by its nodal values: 1 one cell from the box, 0 on it, 3/4 between
        def g1(v, n):
            r = np.minimum(v, n * 2 ** (K + 1) - v) / 2.0 ** (K + 1)
            r = np.minimum(r, 1.0)
            return r * (2 - r)
        s.psi = g1(s.xy[:, 0], nx) * g1(s.xy[:, 1], ny)
        s.psil = np.stack([s.T[n] @ s.psi[s.Tid[n]] for n in range(s.nl)])
        s.psi1 = (np.abs(s.psil - 1) < 1e-14).all(1)
        # leaf-faces: (o, pos, start, L, cm, cp, hang); pos, start in units q
        s.faces = []
        s.cf = [[] for _ in range(s.nl)]
        for n, (k, i, j) in enumerate(s.leaves):
            m = int(s.m[n]); X0, Y0 = int(s.i0[n, 0]), int(s.i0[n, 1])
            for o, (di, dj) in (('v', (-1, 0)), ('v', (1, 0)), ('h', (0, -1)), ('h', (0, 1))):
                nb = s.id.get((k, i + di, j + dj)); hang = False
                up = di + dj > 0
                if nb is not None and not up:
                    continue
                if nb is None:
                    nb = s.id.get((k - 1, (i + di) >> 1, (j + dj) >> 1)) if k > 0 else None
                    hang = True
                if nb is None:
                    continue
                pos = (X0 if o == 'v' else Y0) + (2 * m if up else 0)
                st = Y0 if o == 'v' else X0
                f = len(s.faces)
                cm, cp = (n, nb) if up else (nb, n)
                s.faces.append((o, pos, st, s.hc[n], cm, cp, hang))
                s.cf[cm].append((f, +1)); s.cf[cp].append((f, -1))


class Pose:
    """geometry and function tables at one pose. bodies: list of (f0 array, normals (m,2)): inside = all forms <= 0"""
    def __init__(s, mesh, bodies, delta=1.0, form='none', ng=8, record=True, split=False):
        s.mesh, s.bodies, s.delta, s.form, s.split = mesh, bodies, delta, form, split
        s.grid = form.startswith('BW') or form.startswith('bn')
        M = mesh; q = M.q
        c = np.array([[0, 0], [2, 0], [2, 2], [0, 2]])
        cor = M.i0[:, None, :] + c[None] * M.m[:, None, None]           # (nl, 4, 2) units q
        s.far = np.ones(M.nl, bool); s.dry = np.zeros(M.nl, bool)
        s.fv = []
        for f0, n in bodies:
            F = f0 + n[:, 0] * (cor[..., 0:1] * q) + n[:, 1] * (cor[..., 1:2] * q)      # (nl, 4, m)
            s.fv.append(F)
            s.far &= (F.min(1) >= delta).any(1)
            s.dry |= (F <= 0).all((1, 2))
        s.geo = {}
        s.wet = s.far.copy()
        for n in np.where(~s.far & ~s.dry)[0]:
            Z = s.zones(n)
            if Z:
                s.geo[n] = Z; s.wet[n] = True
        s.facedata()
        if record:                                                 # one record: a leaf is a piece only if at least one of its leaf-faces is wet
            for n in list(s.geo):
                if all(s.fd[f] is None for f, _ in mesh.cf[n]):
                    del s.geo[n]; s.wet[n] = False
        s.pieces()
        s.funcs()

    # -- pieces: element e < nl is leaf e (its first connected part when split); further parts get e >= nl
    def pieces(s):
        M = s.mesh; s.leaf = list(range(M.nl)); s.parts = [[n] for n in range(M.nl)]
        if s.split:
            wet, far = list(s.wet), list(s.far)
            for n in list(s.geo):
                C = connected(s.geo[n], M.hc[n]); Z = s.geo[n]
                for k, c in enumerate(C):
                    e = n if k == 0 else len(s.leaf)
                    if k:
                        s.leaf.append(n); wet.append(True); far.append(False); s.parts[n].append(e)
                    s.geo[e] = [Z[i] for i in c]
            s.wet, s.far = np.array(wet), np.array(far)
        s.ne = len(s.leaf); s.leaf = np.array(s.leaf)
        s.fbit = [None] * len(M.faces); s.ef = [[] for _ in range(s.ne)]     # per face: (part below, part above, bit); per element: (face, sign, its bits or None)
        for f, (o, pos, st, L, cm, cp, hang) in enumerate(M.faces):
            D = s.fd[f]
            if D is None:
                continue
            s.fbit[f] = [(s.side(cm, f, b), s.side(cp, f, b), b) for b in D['bits']]
            for n, k, sg in ((cm, 0, 1), (cp, 1, -1)):
                for e in s.parts[n]:
                    own = [t[2] for t in s.fbit[f] if t[k] == e]
                    if len(s.parts[n]) == 1:
                        s.ef[e].append((f, sg, None))
                    elif own:
                        s.ef[e].append((f, sg, own))
        if s.split:
            for e in list(s.geo):
                if not s.ef[e] and len(s.parts[s.leaf[e]]) > 1:
                    s.wet[e] = False; del s.geo[e]; s.parts[s.leaf[e]].remove(e)
        # regions: elements joined through wet bits
        up = list(range(s.ne))
        for T in s.fbit:
            for a, b, _ in T or []:
                union(up, a, b)
        s.region = np.array([root(up, e) for e in range(s.ne)])
        # node copies: one global unknown for each connected group of parts in the node's support
        s.Tid = [M.Tid[n] for n in s.leaf]; s.nc = M.nn; s.copyof = list(range(M.nn))
        if s.split:
            up = {(e, g): (e, g) for e in np.where(s.wet)[0] for g in s.Tid[e]}
            for T in s.fbit:
                for a, b, _ in T or []:
                    for g in np.intersect1d(s.Tid[a], s.Tid[b]):
                        union(up, (a, g), (b, g))
            num = {}; seen = set(); new = {}
            for e in np.where(s.wet)[0]:
                ids = []
                for g in s.Tid[e]:
                    r = root(up, (e, g))
                    if r not in num:
                        if g in seen:
                            num[r] = s.nc; s.nc += 1; s.copyof.append(g)
                        else:
                            num[r] = g; seen.add(g)
                    ids.append(num[r])
                new[e] = np.array(ids)
            for e, v in new.items():
                s.Tid[e] = v
        s.copyof = np.array(s.copyof)

    def side(s, n, f, bit):
        """the part of leaf n that holds the wet bit of face f"""
        if len(s.parts[n]) == 1:
            return n
        M = s.mesh; o, pos, st, L = M.faces[f][:4]; ax = 0 if o == 'v' else 1
        xf = (pos - M.i0[n, ax]) * M.q; off = (st - M.i0[n, 1 - ax]) * M.q; best = (0.0, n)
        for e in s.parts[n]:
            w = 0.0
            for P, _ in s.geo[e]:
                on = np.abs(P[:, ax] - xf) <= 1e-13 * M.hc[n]
                if on.sum() >= 2:
                    v = P[on, 1 - ax]; w += max(0.0, min(v.max(), off + bit[1]) - max(v.min(), off + bit[0]))
            if w > best[0]:
                best = (w, e)
        return best[1]

    def moments(s, e):
        """int w, and int w d^2 for the distance d from each of the leaf's four sides: 'v' at 0, 'v' at h, 'h' at 0, 'h' at h"""
        if e not in s.mom:
            h = s.mesh.hc[s.leaf[e]]
            if s.far[e]:
                s.mom[e] = (h * h, {(0, 0): h ** 4 / 3, (0, 1): h ** 4 / 3, (1, 0): h ** 4 / 3, (1, 1): h ** 4 / 3})
            else:
                x, y, wq, ix = QM.pts(s.geo[e]); w = weight(s.geo[e], ix, x, y)[0] * wq
                s.mom[e] = (w.sum(), {(0, 0): w @ x ** 2, (0, 1): w @ (h - x) ** 2, (1, 0): w @ y ** 2, (1, 1): w @ (h - y) ** 2})
        return s.mom[e]

    def centre(s, f, bits):
        x, g = gauss01(6); I = J = 0.0
        for a, b, tf in s.segs(f):
            if bits is None or any(t[0] <= a and b <= t[1] for t in bits):
                w = np.ones_like(x); y = a + (b - a) * x
                for A, S in tf:
                    t = A + S * y; w = w * t * (2 - t)
                I += (b - a) * (g @ w); J += (b - a) * (g @ (w * y))
        return (float(J / I), float(s.wlen(f, bits))) if I > 0 else (0.0, 1.0)

    def dryarea(s, n):
        if s.far[n]:
            return 0.0
        if n not in s.da:
            s.da[n] = sum(parea(P) for P, t in s.zones(n, True) if not np.any(t[-1]) or not np.any(t[0]))
        return s.da[n]

    def depth(s, f, e):
        o, _, _, _, cm = s.mesh.faces[f][:5]; a, b = s.moments(e)
        return max(np.sqrt(b[(0 if o == 'v' else 1, 1 if s.leaf[e] == cm else 0)] / a), 1e-300)

    def wint(s, f, bit):
        x, g = gauss01(4); I = 0.0
        for a, b, tf in s.segs(f):
            if bit[0] <= a and b <= bit[1]:
                w = np.ones_like(x)
                for A, S in tf:
                    t = A + S * (a + (b - a) * x); w = w * t * (2 - t)
                I += (b - a) * (g @ w)
        return max(I, 1e-300)

    def reach(s, f, el, bits=None):
        """form bn: 1/R = 1/l + 1/(2 r), l = (int w)^2 / int w^2 on the face, r = the root mean square distance (weight w) of the fluid of the elements el from the face"""
        o, pos, st, L, cm, cp, hang = s.mesh.faces[f]; ax = 0 if o == 'v' else 1
        m0 = m2 = 0.0
        for e in el:
            a, b = s.moments(e); m0 += a; m2 += b[(ax, 1 if s.leaf[e] == cm else 0)]
        l = s.wlen(f, bits); r = np.sqrt(m2 / m0)
        return 1 / (1 / l + 1 / (2 * r)) if r > 0 else l

    # -- geometry
    def zones(s, n, body=False):
        """convex polygons (local coordinates) with the weight's linear forms t_b (nb, 3); body=True: also the dry part"""
        h = s.mesh.hc[n]
        Z = [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [])]
        dl = s.delta
        for (f0, nn), F in zip(s.bodies, s.fv):
            v0 = F[n, 0]                                               # values at the cell's corner
            fs = np.concatenate([v0[:, None], nn], 1)
            Zn = []
            for P, tf in Z:
                for k in range(len(fs)):
                    if F[n, :, k].max() <= 0:
                        continue
                    Q = clipf(P, fs[k])
                    for j in range(len(fs)):
                        if Q is None:
                            break
                        if j != k:
                            Q = clipf(Q, fs[k] - fs[j])
                    if Q is None:
                        continue
                    a = clipf(Q, np.array([dl, 0, 0]) - fs[k])
                    if a is not None:
                        Zn.append((a, tf + [fs[k] / dl]))
                    a = clipf(Q, fs[k] - np.array([dl, 0, 0]))
                    if a is not None:
                        Zn.append((a, tf + [np.array([1.0, 0, 0])]))
                if body:
                    Q = P
                    for k in range(len(fs)):
                        Q = clipf(Q, -fs[k])
                        if Q is None:
                            break
                    if Q is not None:
                        Zn.append((Q, tf + [np.zeros(3)]))
            Z = Zn
        return [(P, t) for P, t in Z if parea(P) > 0]

    def facedata(s):
        M = s.mesh; q = M.q
        s.fd = [None] * len(M.faces)
        s.nwet = 0
        for f, (o, pos, st, L, cm, cp, hang) in enumerate(M.faces):
            if s.far[cm] and s.far[cp]:
                s.fd[f] = dict(whole=True, l=L, e=0.0, dry=[], bits=[(0.0, L)], ends=None); continue
            if not (s.wet[cm] and s.wet[cp]):
                continue
            p0 = (pos * q, st * q) if o == 'v' else (st * q, pos * q)
            en = st + int(round(L / q))
            p1 = (pos * q, en * q) if o == 'v' else (en * q, pos * q)
            dry = []; ends = []
            for f0, nn in s.bodies:
                A = f0 + nn[:, 0] * p0[0] + nn[:, 1] * p0[1]; B = f0 + nn[:, 0] * p1[0] + nn[:, 1] * p1[1]
                ends.append((A, B))
                lo, hiE, no = 0.0, 0.0, False
                eA, eB = [], []
                for a, b in zip(A, B):
                    if a <= 0 and b <= 0:
                        continue
                    if a > 0 and b > 0:
                        no = True; break
                    if a > 0:                       # decreasing: dry from sA on
                        lo = max(lo, L * a / (a - b)); eB.append(L * (-b) / (a - b))
                    else:                           # increasing: dry up to L - (b part)
                        hiE = max(hiE, L * b / (b - a)); eA.append(L * (-a) / (b - a))
                if no:
                    continue
                e = min(eB) if (eB and not eA) else min(eA) if (eA and not eB) else L - lo - hiE
                if e <= 0:
                    continue
                dry.append((lo, hiE, e))
            dry.sort()
            bits = []; cur = 0.0; whole_dry = False
            tot = 0.0
            for lo, hiE, e in dry:
                if lo > cur:
                    bits.append((cur, lo)); tot += lo - cur
                if L - hiE >= cur:                       # a nested dry part must not move the front back
                    cur = L - hiE; last = hiE
            if not dry:
                bits = [(0.0, L)]; tot = L
            elif last > 0:
                bits.append((cur, L)); tot += last
            if tot <= 0:
                continue
            s.fd[f] = dict(whole=not dry, l=tot, e=sum(d[2] for d in dry), dry=[(d[0], d[2]) for d in dry], bits=bits, ends=ends)

    def segs(s, f):
        """wet sub-segments of a leaf-face on which the weight is one polynomial: (s0, s1, [t forms (A, slope)])"""
        o, pos, st, L, cm, cp, hang = s.mesh.faces[f]
        D = s.fd[f]
        if D['ends'] is None:
            return [(0.0, L, [(1.0, 0.0)])]
        out = []
        for b0, b1 in D['bits']:
            br = {b0, b1}
            for A, B in D['ends']:
                S = (B - A) / L
                for k in range(len(A)):
                    if S[k] != 0:
                        br.add((s.delta - A[k]) / S[k])
                    for j in range(k):
                        if S[k] != S[j]:
                            br.add((A[j] - A[k]) / (S[k] - S[j]))
            br = sorted(x for x in br if b0 <= x <= b1)
            for a, b in zip(br[:-1], br[1:]):
                if not b > a:
                    continue
                m = (a + b) / 2; tf = []
                for A, B in D['ends']:
                    S = (B - A) / L; v = A + S * m; k = int(np.argmax(v))
                    tf.append((1.0, 0.0) if v[k] >= s.delta else (A[k] / s.delta, S[k] / s.delta))
                out.append((a, b, tf))
        return out

    def wlen(s, f, bits=None):
        """(int w)^2 / int w^2 along a leaf-face: L where w = 1 all along, a bit's size for a small bit; smooth as bits come, go, split"""
        x, g = gauss01(8); I = J = 0.0
        for a, b, tf in s.segs(f):
            if bits is not None and not any(t[0] <= a and b <= t[1] for t in bits):
                continue
            w = 1.0
            for A, S in tf:
                t = A + S * (a + (b - a) * x); w = w * t * (2 - t)
            I += (b - a) * (g @ (w * np.ones_like(x))); J += (b - a) * (g @ (w * w * np.ones_like(x)))
        return I * I / J if J > 0 else (s.fd[f]['l'] if bits is None else sum(t[1] - t[0] for t in bits))

    # -- function tables
    def funcs(s):
        M = s.mesh
        W = np.where(s.wet)[0]
        cnt = np.zeros(s.nc, int); s.mom = {}
        for n in W:
            cnt[s.Tid[n]] += 1
        ns = s.nc
        s.own = {}
        for n in s.geo:
            nf_ = s.leaf[n]; ids = s.Tid[n]; T = M.T[nf_]
            sh = np.ones(9, bool)
            for a in range(9):
                if not M.hangloc[nf_, a]:
                    g = ids[np.where(T[a] == 1)[0][0]]
                    sh[a] = M.boxn[s.copyof[g]] or M.surf[s.copyof[g]] or cnt[g] >= 2
            own = np.where(~sh)[0]
            pts = np.concatenate([P for P, _ in s.geo[n]])
            a0 = pts.min(0); l = pts.max(0) - a0
            S = sh.reshape(3, 3)                                    # S[b, a]
            zx = (bool(S[:, 0].all()), bool(S[:, 2].all())); zy = (bool(S[0].all()), bool(S[2].all()))
            C = dict(a=a0, l=l, zx=zx, zy=zy, own=own, sh=sh, h=M.hc[nf_], N=None, ids=np.arange(ns, ns + len(own)))
            ns += len(own)
            nf = (3 - sum(zx)) * (3 - sum(zy))
            if nf != len(own):
                pc = [(a, b) for b in range(3) for a in range(3) if S[b, a] and not ((a == 0 and zx[0]) or (a == 2 and zx[1]) or (b == 0 and zy[0]) or (b == 2 and zy[1]))]
                p = np.array(pc) * M.hc[nf_] / 2
                R = s.cand(C, p[:, 0], p[:, 1])[0]
                R = R / np.linalg.norm(R, axis=1)[:, None]
                Vt = np.linalg.svd(R)[2]
                C['N'] = Vt[len(pc):].T
                assert C['N'].shape[1] == len(own)
            s.own[n] = C
        # face functions
        s.bub = [[] for _ in range(s.ne)]
        s.nb = 0; s.phi = []; s.da = {}; s.b0 = ns; s.bubface = []; s.bubcomp = []
        if s.form != 'none':
            for f, D in enumerate(s.fd):
                if D is None:
                    continue
                o, pos, st, L, cm, cp, hang = M.faces[f]
                if s.form[0] == 'A' and not hang and D['e'] == 0:
                    continue
                el = [s.parts[cm], s.parts[cp]]
                if 'v' in s.form:                                  # strength that vanishes: phi = dry share of the two leaves; energy of the function divided by phi, none at phi = 0
                    ph = (s.dryarea(cm) + s.dryarea(cp)) / (M.hc[cm] ** 2 + M.hc[cp] ** 2)
                    if ph <= 0:
                        continue
                else:
                    ph = 1.0
                if s.split and not s.form.endswith('1'):           # one function for each connected group of the two leaves' parts, joined through this face
                    up = {e: e for e in el[0] + el[1]}; G = {}
                    for x, y, t in s.fbit[f]:
                        union(up, x, y)
                    for x, y, t in s.fbit[f]:
                        G.setdefault(root(up, x), []).append(t)
                    J = [(None, t if len(G) > 1 else None, [e for e in el[0] + el[1] if root(up, e) == r]) for r, t in G.items()]
                else:                                              # one function a leaf-face (suffix 1: also beside the split); BWi: one a wet interval
                    J = [(t, [t], el[0] + el[1]) for t in D['bits']] if s.form == 'BWi' else [(None, None, el[0] + el[1])]
                for bit, bits, E in J:
                    lw = 0.0 if s.form[:3] in ('bnp', 'bnw') else s.reach(f, E, bits) if s.form.startswith('bn') else s.wlen(f, bits) if s.grid else 0.0
                    odds = (0, 1) if '2' in s.form else (0,); g = ns + s.nb; s.nb += len(odds); s.phi += [ph] * len(odds); s.bubface += [f] * len(odds); s.bubcomp += [0 if o == 'v' else 1] * len(odds)
                    cl = s.centre(f, bits) if len(odds) > 1 else None
                    for c, side in ((cm, -1), (cp, 1)):
                        ax = 0 if o == 'v' else 1
                        xf = (pos - M.i0[c, ax]) * M.q; off = (st - M.i0[c, 1 - ax]) * M.q
                        for e in s.parts[c]:
                            if e in E:
                                if s.form[:3] in ('bnp', 'bnw'):   # reach part by part: the part's own wet bits on this face and its own fluid
                                    lw = s.reach(f, [e], None if len(s.parts[c]) == 1 else [t[2] for t in s.fbit[f] if t[0 if side < 0 else 1] == e])
                                    if s.form[:3] == 'bnw':        # and by the depth of the parts across the face, by their share of the wet length (weight w)
                                        me, ot = (0, 1) if side < 0 else (1, 0); T = [(t[ot], s.wint(f, t[2])) for t in s.fbit[f] if t[me] == e]; tot = sum(v for _, v in T)
                                        lw = 1 / (1 / lw + sum(v / tot / (2 * s.depth(f, p)) for p, v in T))
                                for od in odds:
                                    s.bub[e].append(dict(bit=bit, o=o, side=side, xf=xf, off=off, L=L, l=D['l'], e=D['e'], dry=D['dry'], bits=D['bits'], hang=hang, id=g + od, f=f, lw=lw, odd=cl if od else 0))
        s.ns = ns + s.nb
        s.cache = {}

    def cand(s, C, x, y):
        VX, DX = box1d(x, C['a'][0], C['l'][0], C['h'], *C['zx']); VY, DY = box1d(y, C['a'][1], C['l'][1], C['h'], *C['zy'])
        return (np.stack([vx * vy for vx in VX for vy in VY], 1), np.stack([dx * vy for dx in DX for vy in VY], 1),
                np.stack([vx * dy for vx in VX for dy in DY], 1))

    def bub_eval(s, b, x, y):
        L, l, e = b['L'], b['l'], b['e']
        al, nn = (y - b['off'], x - b['xf']) if b['o'] == 'v' else (x - b['off'], y - b['xf'])
        sg = b['side']; an = sg * nn
        ins = (al >= 0) & (al <= L)
        if s.grid:                                # grid profile on the whole leaf-face (w does the rest), reach (int w)^2 / int w^2
            R = L if 'cell' in s.form else b['lw']; a0, b0 = b['bit'] or (0.0, L); t = (al - a0) / (b0 - a0); z = 2 * an / R; inn = (ins if b['bit'] is None else (al >= a0) & (al <= b0)) & (z <= 1)
            P, dP, H = 4 * t * (1 - t), 4 * (1 - 2 * t), 1 - z * z
            if b['odd']:
                c, l2 = b['odd']; z1 = (al - c) / l2; P, dP = P * z1, dP * z1 + P * (b0 - a0) / l2      # centred on the wet part and scaled by it: same span as (1 - 2t)
            g, ga, gn = np.where(inn, P * H, 0.0), np.where(inn, dP / (b0 - a0) * H, 0.0), np.where(inn, -4 * sg * P * z / R, 0.0)
            return (g, gn, ga) if b['o'] == 'v' else (g, ga, gn)
        if 'hull' in s.form and b['dry']:                          # diagnostic: profile on the hull of the wet part
            a0, a1 = b['bits'][0][0], b['bits'][-1][1]; lh = a1 - a0
            tau = np.clip((al - a0) / lh, 0, 1); dt = np.where((al > a0) & (al < a1), 1 / lh, 0.0)
            tmt = tau - al / L
        else:
            dr = np.zeros_like(al); on = np.ones_like(al)
            for a, w in b['dry']:
                dr += np.clip(al - a, 0, w); on = np.where((al > a) & (al < a + w), 0.0, on)
            if b['dry'] and b['bits'][-1][1] == L and len(b['bits']) == 1:      # one bit at the far end: from its own start
                wet = np.clip(al - b['bits'][0][0], 0, None)
            else:
                wet = al - dr
            tau = wet / l; dt = on / l
            tmt = (e * al - L * dr) / (l * L)
        le = l
        if s.form.startswith('BS'):                                # smoothed: a dry stretch e runs at speed l/(e+l) in place of 0
            mu, sp_ = tau * l, dt * l
            for a, w in b['dry']:
                r = l / (w + l); mu = mu + r * np.clip(al - a, 0, w); sp_ = np.where((al > a) & (al < a + w), r, sp_)
            le = efflen(b); tau = mu / le; dt = sp_ / le
        P = 4 * tau * (1 - tau); dP = 4 * (1 - 2 * tau) * dt
        R = L if 'cell' in s.form else le
        if s.form[0] == 'A':
            inn = an <= R
            H = np.where(inn, 1 - an / R, 0.0); dH = np.where(inn, -1 / R, 0.0)
            if b['hang'] or l <= L / 2:         # the plain function: same span as the difference: g_L is a lattice function on a conforming face
                g, ga, gn = P * H, dP * H, P * dH
            else:
                t = al / L; P2 = 4 * t * (1 - t); dP2 = 4 * (1 - 2 * t) / L
                dPP = 4 * tmt * (1 - tau - t)
                dtmt = dt - 1 / L
                ddPP = 4 * dtmt * (1 - tau - t) - 4 * tmt * (dt + 1 / L)
                er = 0.0 if R == L else e
                HH = np.where(inn, -an * er / (R * L), -(1 - an / L)); dHH = np.where(inn, -er / (R * L), 1 / L)
                g = dPP * H + P2 * HH; ga = ddPP * H + dP2 * HH; gn = dPP * dH + P2 * dHH
        else:
            z = 2 * an / R; inn = z <= 1
            H = np.where(inn, 1 - z * z, 0.0); dH = np.where(inn, -4 * z / R, 0.0)
            g, ga, gn = P * H, dP * H, P * dH
        g, ga, gn = np.where(ins, g, 0), np.where(ins, ga, 0), np.where(ins, sg * gn, 0)
        return (g, gn, ga) if b['o'] == 'v' else (g, ga, gn)

    def blines(s, n):
        """lines at which the face functions of leaf n change polynomial: (axis, value) in local coordinates"""
        h = s.mesh.hc[s.leaf[n]]; out = set()
        for b in s.bub[n]:
            ax = 1 if b['o'] == 'v' else 0
            for p in [0.0, b['L']] + (list(b['bit']) if b['bit'] else []) + ([] if s.grid else [e for bt in b['bits'] for e in bt]):
                v = b['off'] + p
                if 0 < v < h:
                    out.add((ax, v))
            R = b['L'] if 'cell' in s.form else b['lw'] if s.grid else efflen(b) if s.form.startswith('BS') else b['l']
            if s.form[0] in 'Bb':
                R = R / 2
            v = b['xf'] + b['side'] * R
            if 0 < v < h:
                out.add((1 - ax, v))
        return sorted(out)

    def local(s, n, x, y, own=True, grad=True):
        """values (and gradients) of leaf n's scalar functions, without w: 9 nodal, own, face"""
        h = s.mesh.hc[s.leaf[n]]
        NX, DX = q2(x / h); NY, DY = q2(y / h)
        V = [(NY[:, :, None] * NX[:, None, :]).reshape(len(x), 9)]
        GX = [(NY[:, :, None] * DX[:, None, :]).reshape(len(x), 9) / h]; GY = [(DY[:, :, None] * NX[:, None, :]).reshape(len(x), 9) / h]
        C = s.own.get(n)
        if C is not None and len(C['own']):
            if own:
                v, gx, gy = s.cand(C, x, y)
                if C['N'] is not None:
                    v, gx, gy = v @ C['N'], gx @ C['N'], gy @ C['N']
            else:
                v = gx = gy = np.zeros((len(x), len(C['own'])))
            V.append(v); GX.append(gx); GY.append(gy)
        for b in s.bub[n]:
            v, gx, gy = s.bub_eval(b, x, y)
            V.append(v[:, None]); GX.append(gx[:, None]); GY.append(gy[:, None])
        return np.concatenate(V, 1), np.concatenate(GX, 1), np.concatenate(GY, 1)

    def bkey(s, n):
        return tuple((b['o'], b['side'], b['xf'], b['off'], b['L'], b['hang'], b['lw'], b['odd']) for b in s.bub[n])

    def gather(s, n):
        """(T, ids): local functions = T . global scalar unknowns ids"""
        if n in s.cache:
            return s.cache[n]
        M = s.mesh; T, ids = M.T[s.leaf[n]], s.Tid[n]
        C = s.own.get(n); no = 0 if C is None else len(C['own']); nb = len(s.bub[n])
        if no or nb:
            T = T.copy()
            if no:
                T[C['own']] = 0
            nt = T.shape[1]
            A = np.zeros((9 + no + nb, nt + no + nb)); A[:9, :nt] = T; A[9:, nt:] = np.eye(no + nb)
            T = A; ids = np.concatenate([ids, C['ids'] if no else [], [b['id'] for b in s.bub[n]]]).astype(int)
        s.cache[n] = (T, ids)
        return T, ids


def efflen(b):
    """smoothed length: L - sum e^2/(e+l), written without subtraction; its slope is 0 in e at e = 0"""
    return b['l'] + sum(e * b['l'] / (e + b['l']) for _, e in b['dry'])


def parea(P):
    x, y = P[:, 0] - P[0, 0], P[:, 1] - P[0, 1]
    return (x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2


def split(Z, lines):
    for ax, v in lines:
        f = np.zeros(3); f[0] = -v; f[1 + ax] = 1
        Z2 = []
        for P, t in Z:
            c = P[:, ax]
            if c.min() >= v or c.max() <= v:
                Z2.append((P, t)); continue
            for g in (f, -f):
                Q = clipf(P, g)
                if Q is not None:
                    Z2.append((Q, t))
        Z = Z2
    return Z


class Quad:
    def __init__(s, ng=8):
        s.gx, s.gw = gauss01(ng)
        S, T = np.meshgrid(s.gx, s.gx, indexing='ij'); WS, WT = np.meshgrid(s.gw, s.gw, indexing='ij')
        s.a = (S * (1 - T)).ravel(); s.b = (S * T).ravel(); s.w = (WS * WT * S).ravel()

    def pts(s, Z):
        """points, weights and, for each point, the index of its polygon"""
        P0, E1, E2, ix = [], [], [], []
        for k, (P, _) in enumerate(Z):
            m = len(P) - 2
            P0.append(np.repeat(P[:1], m, 0)); E1.append(P[1:-1] - P[0]); E2.append(P[2:] - P[0]); ix += [k] * m
        P0, E1, E2, ix = np.concatenate(P0), np.concatenate(E1), np.concatenate(E2), np.array(ix)
        det = E1[:, 0] * E2[:, 1] - E1[:, 1] * E2[:, 0]
        g = det > 0
        P0, E1, E2, ix, det = P0[g], E1[g], E2[g], ix[g], det[g]
        X = P0[:, None, :] + s.a[None, :, None] * E1[:, None, :] + s.b[None, :, None] * E2[:, None, :]
        W = det[:, None] * s.w[None]
        return X[..., 0].ravel(), X[..., 1].ravel(), W.ravel(), np.repeat(ix, len(s.w))


def weight(Z, ix, x, y):
    """w, dw at points; Z[k][1] = list of forms t_b, w = prod t(2-t)"""
    TF = np.array([z[1] for z in Z])[ix]                  # (npts, nb, 3)
    w, wx, wy = 1.0, 0.0, 0.0
    for b in range(TF.shape[1]):
        t = TF[:, b, 0] + TF[:, b, 1] * x + TF[:, b, 2] * y
        g = t * (2 - t); d = 2 * (1 - t); gx, gy = d * TF[:, b, 1], d * TF[:, b, 2]
        w, wx, wy = w * g, wx * g + w * gx, wy * g + w * gy
    return w, wx, wy


class Sys:
    """operators at one pose"""
    def __init__(s, pose, quad, cache, load=None):
        s.p, s.quad = pose, quad
        M = pose.mesh; s.M = M
        ns = pose.ns; nl = s.ne = pose.ne
        s.nd = 2 * ns
        I, J, VM, VK = [], [], [], []
        RI, RJ, RV = [], [], []
        s.i1 = np.zeros(ns); s.area = np.zeros(nl)
        s.kpsi = np.zeros((2, s.nd)); s.gpsi = np.zeros((3 * nl, 2)); s.kpp = np.zeros((2, 2))
        s.F = np.zeros(s.nd)
        s.el = {}
        for n in np.where(pose.wet)[0]:
            E = s.element(n, cache, load)
            T, ids = pose.gather(n)
            nu = len(ids); nf = len(T)
            Mg = T.T @ E['M'] @ T
            K = E['K']                                    # (nf,2,nf,2) index [b, d, a, c] symmetric
            Kg = np.einsum('ia,icjd,jb->acbd', T, K, T, optimize=True) if nu * nf > 0 else K
            did = (2 * ids[:, None] + np.arange(2)).ravel()
            I.append(np.repeat(did, 2 * nu)); J.append(np.tile(did, 2 * nu))
            VK.append(Kg.reshape(2 * nu, 2 * nu).ravel()); VM.append(np.kron(Mg, np.eye(2)).ravel())
            Dg = np.einsum('rac,ab->rbc', E['D'], T).reshape(3, 2 * nu)
            RI.append(np.repeat(3 * n + np.arange(3), 2 * nu)); RJ.append(np.tile(did, 3)); RV.append(Dg.ravel())
            s.area[n] = E['area']
            if load is not None:
                np.add.at(s.F, did, (T.T @ E['F']).ravel())
            if M.psi1[pose.leaf[n]]:
                np.add.at(s.i1, ids, T.T @ E['m1'])
            else:
                assert pose.far[n] or load is not None or getattr(M, 'anylift', False)
                ps = np.zeros(nf); ps[:9] = M.psil[pose.leaf[n]]
                np.add.at(s.i1, ids, T.T @ (E['M'] @ ps))
                for c in range(2):
                    k = np.einsum('icj,i->jc', K[:, :, :, c].transpose(0, 1, 2), ps)      # a(phi_i e_c', psi e_c)
                    np.add.at(s.kpsi[c], did, (T.T @ np.einsum('icj,j->ic', K[:, :, :, c], ps)).ravel())
                    s.gpsi[3 * n:3 * n + 3, c] = E['D'][:, :, c] @ ps
                    for d in range(2):
                        s.kpp[c, d] += ps @ K[:, c, :, d] @ ps
        cat = np.concatenate
        s.K = sp.csr_matrix((cat(VK), (cat(I), cat(J))), shape=(s.nd, s.nd)); s.Ma = sp.csr_matrix((cat(VM), (cat(I), cat(J))), shape=(s.nd, s.nd))
        s.B = sp.csr_matrix((cat(RV), (cat(RI), cat(RJ))), shape=(3 * nl, s.nd))
        if 'v' in pose.form and pose.nb:                           # (1 / phi - 1) times the function's own energy
            k = 2 * (pose.b0 + np.arange(pose.nb)) + np.array(pose.bubcomp); e = np.zeros(s.nd); e[k] = s.K.diagonal()[k] * (1 / np.array(pose.phi) - 1); s.K = (s.K + sp.diags(e)).tocsr()
        ok = np.ones(s.nd, bool)
        bx = np.where(M.boxn[pose.copyof])[0]; ok[2 * bx] = False; ok[2 * bx + 1] = False
        for k, c in enumerate(pose.bubcomp):
            ok[2 * (pose.b0 + k) + 1 - c] = False
        s.ok = ok

    def element(s, n, cache, load):
        p = s.p; M = s.M
        far = p.far[n]; lf = p.leaf[n]
        key = None
        if far and load is None and all(p.far[M.faces[b['f']][4]] and p.far[M.faces[b['f']][5]] for b in p.bub[n]):
            key = (M.lev[lf], p.form, p.bkey(n))
            if key in cache:
                return cache[key]
        h = M.hc[lf]
        Z = p.geo[n] if not far else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
        Z = split(Z, p.blines(n))
        x, y, wq, ix = s.quad.pts(Z)
        w, wx, wy = weight(Z, ix, x, y)
        V, GX, GY = p.local(n, x, y)
        Fv = V * w[:, None]; Fx = V * wx[:, None] + GX * w[:, None]; Fy = V * wy[:, None] + GY * w[:, None]
        Wc = wq[:, None]; nf = V.shape[1]
        E = {}
        E['M'] = Fv.T @ (Fv * Wc)
        xx = Fx.T @ (Fx * Wc); xy = Fx.T @ (Fy * Wc); yy = Fy.T @ (Fy * Wc); lap = xx + yy
        K = np.zeros((nf, 2, nf, 2))
        K[:, 0, :, 0] = lap + xx; K[:, 1, :, 1] = lap + yy; K[:, 0, :, 1] = xy.T; K[:, 1, :, 0] = xy     # a(phi_i e_c, phi_j e_d) = delta lap + int d_d phi_i d_c phi_j
        E['K'] = K
        E['m1'] = wq @ Fv; E['area'] = wq.sum()
        xm, ym = wq @ x / E['area'], wq @ y / E['area']
        if far:
            lx = ly = h
            q = np.stack([np.ones_like(x), (x - xm) / lx, (y - ym) / ly]) * wq
            E['D'] = np.stack([q @ Fx, q @ Fy], 2)                        # (3, nf, 2)
        else:
            C = p.own[n]; lx, ly = C['l']
            D = np.zeros((3, nf, 2))
            D[1, :, 0] -= E['m1'] / lx; D[2, :, 1] -= E['m1'] / ly
            for f, sg, mine in p.ef[n]:
                o, pos, st, L, cm, cp, hang = M.faces[f]
                ax = 0 if o == 'v' else 1
                xf = (pos - M.i0[lf, ax]) * M.q; off = (st - M.i0[lf, 1 - ax]) * M.q
                for a, b, tf in p.segs(f):
                    if mine is not None and not any(t[0] <= a and b <= t[1] for t in mine):
                        continue
                    al = a + (b - a) * s.quad.gx; wg = (b - a) * s.quad.gw
                    ww = np.ones_like(al)
                    for A, S in tf:
                        t = A + S * al; ww = ww * t * (2 - t)
                    X, Y = (np.full_like(al, xf), al + off) if o == 'v' else (al + off, np.full_like(al, xf))
                    v = p.local(n, X, Y, own=False)[0] * (ww * wg)[:, None]
                    D[0, :, ax] += sg * v.sum(0); D[1, :, ax] += sg * (((X - xm) / lx) @ v); D[2, :, ax] += sg * (((Y - ym) / ly) @ v)
            E['D'] = D
        if load is not None:
            X, Y = x + M.i0[lf, 0] * M.q, y + M.i0[lf, 1] * M.q
            f = load(X, Y); E['F'] = np.stack([Fv.T @ (wq * f[0]), Fv.T @ (wq * f[1])], 1)
        if key is not None:
            cache[key] = E
        return E

    # -- solve: (rr M + mu K) v + B' lam = rhs, B v = g
    def solve(s, rhs, g, rr=0.0, mu=1.0, drop=()):
        A = mu * s.K if rr == 0 else rr * s.Ma + mu * s.K
        d = A.diagonal()
        keep = np.where((d > 0) & s.ok)[0]
        sc = 1 / np.sqrt(d[keep])
        S = sp.diags(sc)
        As = S @ A[keep][:, keep] @ S
        act = np.repeat(s.p.wet, 3)
        for r in np.unique(s.p.region[s.p.wet]):                   # one net-flux row out in each region (their sum is 0)
            act[3 * int(np.argmax(np.where(s.p.region == r, s.area, -1)))] = False
        act[list(drop)] = False
        rows = np.where(act)[0]
        Bs = s.B[rows][:, keep] @ S
        rn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
        rows, Bs, rn = rows[rn > 0], Bs[rn > 0], rn[rn > 0]
        Bs = sp.diags(1 / rn) @ Bs
        Km = sp.bmat([[As, Bs.T], [Bs, None]], format='csc')
        b = np.concatenate([rhs[keep] * sc, g[rows] / rn])
        lu = spl.splu(Km); x = lu.solve(b)
        for _ in range(2):
            x = x + lu.solve(b - Km @ x)
        s.res = float(np.abs(Km @ x - b).max())
        v = np.zeros(s.nd); v[keep] = x[:len(keep)] * sc
        lam = np.zeros(3 * s.ne); lam[rows] = x[len(keep):] / rn
        s.nk, s.nr = len(keep), len(rows)
        return v, lam

    def drag(s, U, mu=1.0, drop=()):
        """steady: force on the body moving with velocity U in the closed box"""
        U = np.asarray(U, float)
        v, lam = s.solve(-mu * (U @ s.kpsi), -(s.gpsi @ U), 0.0, mu, drop)
        F = np.array([-(mu * (s.kpsi[c] @ v + s.kpp[c] @ U) + lam @ s.gpsi[:, c]) for c in range(2)])
        return F, v, lam


def polybody(c, ang, off, nrm=None):
    """forms of a convex polygon: outward normals at angles ang (or given), offsets off from the centre c"""
    n = np.stack([np.cos(ang), np.sin(ang)], 1) if nrm is None else np.asarray(nrm, float)
    return (-(n @ np.asarray(c, float)) - np.asarray(off, float), n)


class Motion:
    def __init__(s, mesh, body, c0, U, rho=1.0, mu=1.0, form='none', delta=1.0, ng=8, split=False):
        """body = (angles, offsets); centre c0 + U t"""
        s.mesh, s.body, s.c0, s.U, s.rho, s.mu, s.form, s.delta = mesh, body, np.array(c0, float), np.array(U, float), rho, mu, form, delta
        s.quad = Quad(ng); s.cache = {}; s.split = split

    def pose(s, t):
        return Pose(s.mesh, [polybody(s.c0 + s.U * t, *s.body)], s.delta, s.form, split=s.split)

    def coefs(s, p, v):
        return {n: (lambda T, ids: T @ v.reshape(-1, 2)[ids])(*p.gather(n)) for n in np.where(p.wet)[0]}

    def oldload(s, S, po, co, Uo):
        """L = int phi_i u_old (vector unknowns), and int psi u_old over the new fluid"""
        p = S.p; M = s.mesh
        L = np.zeros(S.nd); tot = np.zeros(2); s.umax = (0.0, -1, 0.0)      # largest |old field| read this step, relative to the wall's speed; its leaf; the leaf's old area over h^2
        Lt = L.reshape(-1, 2)
        for n in np.where(p.wet)[0]:
            T, ids = p.gather(n)
            lf = p.leaf[n]; ps = M.psil[lf]
            if p.far[n] and po.far[lf] and p.bkey(n) == po.bkey(lf):
                E = S.element(n, s.cache, None)
                u = co[n].copy(); u[:9] += ps[:, None] * Uo
                Mu = E['M'] @ u
                np.add.at(Lt, ids, T.T @ Mu); tot += ps @ Mu[:9]
                continue
            h = M.hc[lf]
            Z = p.geo[n] if not p.far[n] else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
            Z = split(Z, p.blines(n))
            FULL = np.array([[0, 0], [h, 0], [h, h], [0, h]], float); Zo = []; ow = []
            if po.far[lf]:
                for z in split([(FULL, [np.array([1.0, 0, 0])])], po.blines(lf)):
                    Zo.append(z); ow.append(lf)
            elif any(po.wet[e] for e in po.parts[lf]):
                for e in [e for e in po.parts[lf] if po.wet[e]]:
                    for z in split(po.geo[e], po.blines(e)):
                        Zo.append(z); ow.append(e)
                for z in po.zones(lf, True):
                    if not np.any(z[1][0]):
                        Zo.append(z); ow.append(-1)
            else:
                Zo.append((FULL, [np.zeros(3)])); ow.append(-1)
            Q = []
            bo = [(P.min(0), P.max(0), edges(P), t, e) for (P, t), e in zip(Zo, ow)]
            for P, t in Z:
                a, b = P.min(0), P.max(0)
                for a2, b2, ed, t2, e2 in bo:
                    if a[0] >= b2[0] or a[1] >= b2[1] or b[0] <= a2[0] or b[1] <= a2[1]:
                        continue
                    R = P
                    for f in ed:
                        R = clipf(R, f)
                        if R is None:
                            break
                    if R is not None:
                        Q.append((R, t, t2, e2))
            Zn = [(R, t) for R, t, _, _ in Q]; Zp = [(R, t2) for R, _, t2, _ in Q]; eo = np.array([q_[3] for q_ in Q])
            x, y, wq, ix = s.quad.pts(Zn)
            V = p.local(n, x, y)[0]; w = weight(Zn, ix, x, y)[0]
            pv = np.ones(len(x)) if M.psi1[lf] else (q2(y / h)[0][:, :, None] * q2(x / h)[0][:, None, :]).reshape(len(x), 9) @ ps
            u = pv[:, None] * Uo
            wo = weight(Zp, ix, x, y)[0]
            for e2 in np.unique(eo):
                if e2 >= 0:
                    k = eo[ix] == e2; u[k] += (po.local(e2, x[k], y[k])[0] @ co[e2]) * wo[k][:, None]
            um = float(np.sqrt((u * u).sum(1)).max()) / max(np.linalg.norm(s.U), 1e-300)
            if um > s.umax[0]:
                s.umax = (um, int(n), float(sum(parea(P) for P, _ in po.geo[lf]) / h ** 2) if po.wet[lf] and not po.far[lf] else float(po.wet[lf]))
            uq = u * wq[:, None]
            np.add.at(Lt, ids, T.T @ (V.T @ (uq * w[:, None]))); tot += pv @ uq
        return L, tot

    def run(s, t0, dt, nst, twin=True, state=None, log=None):
        """from rest at t0 (impulsive start)"""
        U = s.U; po = s.pose(t0); co = {n: np.zeros((len(po.gather(n)[0]), 2)) for n in np.where(po.wet)[0]}; Uo = np.zeros(2)
        rr = s.rho / dt; out = []; s.last = None; s.nev = []
        spp = None
        for k in range(1, nst + 1):
            t = t0 + k * dt
            p = s.pose(t); S = Sys(p, s.quad, s.cache)
            L, tot = s.oldload(S, po, co, Uo)
            i1U = np.outer(S.i1, U).ravel()
            rhs = rr * (L - i1U) - s.mu * (U @ S.kpsi); g = -(S.gpsi @ U)
            if spp is None:
                spp = 0.0
            pp = sum(s.mesh.psil[p.leaf[n]] @ S.element(n, s.cache, None)['M'][:9, :9] @ s.mesh.psil[p.leaf[n]] if not s.mesh.psi1[p.leaf[n]] else S.area[n] for n in np.where(p.wet)[0])
            def force(v, lam):
                vv = v.reshape(-1, 2)
                return np.array([-(rr * (pp * U[c] + S.i1 @ vv[:, c] - tot[c]) + s.mu * (S.kpsi[c] @ v + S.kpp[c] @ U) + lam @ S.gpsi[:, c]) for c in range(2)])
            v, lam = S.solve(rhs, g, rr, s.mu)
            res = S.res
            F = force(v, lam)
            r = dict(k=k, t=t, F=F.tolist(), umax=s.umax, res=res, nk=S.nk, nb=p.nb, births=[], deaths=[])
            if k > 1:
                nl = s.mesh.nl; b = np.where(p.wet[:nl] & ~po.wet[:nl])[0]
                r['births'] = [(int(n), float(S.area[n] / s.mesh.hc[n] ** 2)) for n in b]; r['deaths'] = [int(n) for n in np.where(po.wet[:nl] & ~p.wet[:nl])[0]]
                if twin and len(b):
                    v2, lam2 = S.solve(rhs, g, rr, s.mu, drop=[3 * n for n in b])
                    d = v - v2
                    r['Ftwin'] = force(v2, lam2).tolist(); r['dvM'] = float(np.sqrt(abs(d @ (S.Ma @ d))))
            out.append(r)
            if log:
                log(r)
            co = s.coefs(p, v); po = p; Uo = U
            s.last = (p, S, v)
        return out


def edges(P):
    """the convex polygon's (counter-clockwise) edges as forms >= 0 inside, unit normals"""
    E = np.roll(P, -1, 0) - P; L = np.hypot(E[:, 0], E[:, 1])
    g = L > 0
    n = np.stack([-E[g, 1], E[g, 0]], 1) / L[g, None]
    return np.concatenate([-(n * P[g]).sum(1)[:, None], n], 1)


QM = Quad(5)                                                       # exact to degree 8: w d^2 for up to two bodies has degree 6


def root(up, a):
    while up[a] != a:
        up[a] = up[up[a]]; a = up[a]
    return a


def union(up, a, b):
    a, b = root(up, a), root(up, b)
    if a != b:
        if a > b:
            a, b = b, a
        up[b] = a


def connected(Z, h):
    """groups of polygons joined along an edge piece of positive length"""
    E = []
    for i, (P, _) in enumerate(Z):
        for k in range(len(P)):
            a, b = P[k], P[(k + 1) % len(P)]; d = b - a; L = np.hypot(*d)
            if L > 1e-14 * h:
                E.append((i, a, d / L, L))
    up = list(range(len(Z)))
    for x, (i, a, d, L) in enumerate(E):
        for j, a2, d2, L2 in E[x + 1:]:
            if i == j or root(up, i) == root(up, j) or d @ d2 > 0:
                continue
            n = np.array([-d[1], d[0]]); u, v = (a2 - a) @ d, (a2 + L2 * d2 - a) @ d
            lo, hi = max(0.0, min(u, v)), min(L, max(u, v))
            if hi - lo <= 1e-13 * h:
                continue
            hu, hv = (a2 - a) @ n, (a2 + L2 * d2 - a) @ n              # distance between the edges at both ends of the overlap
            g = lambda t: hu + (hv - hu) * (t - u) / (v - u)
            if max(abs(g(lo)), abs(g(hi))) <= 1e-13 * h:
                union(up, i, j)
    G = {}
    for i in range(len(Z)):
        G.setdefault(root(up, i), []).append(i)
    return [G[k] for k in sorted(G)]
