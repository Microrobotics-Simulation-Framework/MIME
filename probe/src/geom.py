"""Plane scenes of convex pieces and discs, and quadrature triangles of the fluid part of lattice boxes."""
import numpy as np
from numba import njit


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def turn(p, a, c=(0., 0.)):
    c = np.asarray(c, float); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p, float) - c) @ R.T + c


class Solid:
    """outline: closed polygons (list of vertex arrays); conv: convex pieces, counter-clockwise; circ: (cx, cy, R);
    lines: zero-thickness walls (x0 y0 x1 y1). body: index of the rigid body it belongs to, -1 fixed."""
    def __init__(s, conv=(), circ=(), outline=None, lines=(), body=-1):
        s.conv = [np.asarray(c, float) for c in conv]; s.circ = [tuple(map(float, c)) for c in circ]
        s.outline = s.conv if outline is None else [np.asarray(c, float) for c in outline]
        s.lines = [np.asarray(l, float).reshape(2, 2) for l in lines]; s.body = body

    def map(s, f, ):
        return Solid([f(c) for c in s.conv], [tuple(f(np.array([[c[0], c[1]]]))[0]) + (c[2],) for c in s.circ],
                     [f(c) for c in s.outline], [f(l) for l in s.lines], s.body)

    def segs(s):
        o = [np.hstack([p, np.roll(p, -1, 0)]) for p in s.outline] + [l.reshape(1, 4) for l in s.lines]
        return np.vstack(o) if o else np.zeros((0, 4))


class Scene:
    """dom: convex cavity (its rim is part of solid 0); solids[0] is the fixed wall."""
    def __init__(s, dom, solids, centres):
        s.dom = np.asarray(dom, float); s.solids = solids; s.centres = [np.asarray(c, float) for c in centres]

    def placed(s, ang=0., shift=(0., 0.)):
        sh = np.asarray(shift, float); f = lambda p: turn(p, ang) + sh
        return Scene(f(s.dom), [q.map(f) for q in s.solids], [f(c[None])[0] for c in s.centres])


def discpoly(c, R, others, eps):
    """vertices on the disc, sagitta at most eps * local distance to the others, area kept."""
    a = [0.]; tot = 2 * np.pi
    while a[-1] < tot:
        p = np.array([c[0] + R * np.cos(a[-1]), c[1] + R * np.sin(a[-1])])
        d = max(others(p), 1e-7); a.append(a[-1] + min(.05, np.sqrt(8 * eps * min(d, R) / R)))
    a = np.array(a[:-1]); st = np.diff(np.append(a, 2 * np.pi)) / 2      # half angles; radius raised so that each chord keeps the area
    r = R * (1 + (st ** 2 + np.roll(st, 1) ** 2) / 6)
    v = np.c_[c[0] + r * np.cos(a), c[1] + r * np.sin(a)]; dA = 0.
    return v, dA


def segdist(p, S):
    d = S[:, 2:] - S[:, :2]; r = p - S[:, :2]; t = np.clip((r * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0, 1)
    return np.sqrt(((r - t[:, None] * d) ** 2).sum(1))


@njit(cache=True)
def _clip(P, n, ax, ay, bx, by, side, Q):
    """part of polygon P (n vertices) on the left (side 1) or right (-1) of the line a to b."""
    m = 0; dx = bx - ax; dy = by - ay
    for i in range(n):
        x0 = P[i, 0]; y0 = P[i, 1]; j = i + 1 if i + 1 < n else 0; x1 = P[j, 0]; y1 = P[j, 1]
        f0 = side * (dx * (y0 - ay) - dy * (x0 - ax)); f1 = side * (dx * (y1 - ay) - dy * (x1 - ax))
        if f0 >= 0:
            Q[m, 0] = x0; Q[m, 1] = y0; m += 1
        if (f0 > 0 and f1 < 0) or (f0 < 0 and f1 > 0):
            t = f0 / (f0 - f1); Q[m, 0] = x0 + t * (x1 - x0); Q[m, 1] = y0 + t * (y1 - y0); m += 1
        if m > 1020: raise ValueError('polygon buffer')
    return m


@njit(cache=True)
def _area(P, n):
    a = 0.
    for i in range(1, n - 1):
        a += (P[i, 0] - P[0, 0]) * (P[i + 1, 1] - P[0, 1]) - (P[i + 1, 0] - P[0, 0]) * (P[i, 1] - P[0, 1])
    return .5 * a


@njit(cache=True)
def _sd(x, y, s):
    dx = s[2] - s[0]; dy = s[3] - s[1]; L = dx * dx + dy * dy
    t = ((x - s[0]) * dx + (y - s[1]) * dy) / L if L > 0 else 0.
    t = min(1., max(0., t)); return np.hypot(x - s[0] - t * dx, y - s[1] - t * dy)


@njit(cache=True)
def boxes(x0, y0, hx, dom, V, off, nedge, seg, sid, nb, circ, cid, corn, beta, eps, maxd, cap):
    """leaf boxes of the lattice box (x0, y0, side hx), cut exactly. Returns uncut boxes and triangles."""
    B = np.empty((cap, 3)); nB = 0; T = np.empty((cap, 6)); nT = 0
    st = np.empty((4096, 4)); ns = 1; st[0, 0] = x0; st[0, 1] = y0; st[0, 2] = hx; st[0, 3] = 0
    L = np.empty((900, 1024, 2)); nL = np.empty(900, np.int64); M = np.empty((900, 1024, 2)); nM = np.empty(900, np.int64)
    nsol = 0
    for i in range(len(sid)): nsol = max(nsol, sid[i] + 1)
    for i in range(len(cid)): nsol = max(nsol, cid[i] + 1)
    ds = np.empty(nsol); tmp = np.empty((1024, 2)); cur = np.empty((1024, 2))
    nd = len(dom); nc = len(off) - 1
    while ns > 0:
        ns -= 1; x = st[ns, 0]; y = st[ns, 1]; h = st[ns, 2]; dep = st[ns, 3]; cx = x + h / 2; cy = y + h / 2; hd = h * .70710678
        # outside the cavity or inside a convex piece?
        out = False; incut = False
        for i in range(nd):
            j = (i + 1) % nd; dx = dom[j, 0] - dom[i, 0]; dy = dom[j, 1] - dom[i, 1]; l = np.hypot(dx, dy)
            f = (dx * (cy - dom[i, 1]) - dy * (cx - dom[i, 0])) / l
            if f < -hd: out = True
            if abs(f) <= hd: incut = True
        if out: continue
        for c in range(nc):
            m = 1e300; n = off[c + 1] - off[c]
            for i in range(n):
                a = off[c] + i; b = off[c] + (i + 1) % n; dx = V[b, 0] - V[a, 0]; dy = V[b, 1] - V[a, 1]; l = np.hypot(dx, dy)
                if l == 0: continue
                f = (dx * (cy - V[a, 1]) - dy * (cx - V[a, 0])) / l
                if f < m: m = f
            if m > hd: out = True; break
            if m >= -hd: incut = True
        if out: continue
        # scales
        ds[:] = 1e300; e1 = 1e300; k1 = -1
        for k in range(len(seg)):
            d = _sd(cx, cy, seg[k])
            if d < ds[sid[k]]: ds[sid[k]] = d
            if d < e1: e1 = d; k1 = k
        G2 = 1e300
        if k1 >= 0:
            for k in range(len(seg)):
                if sid[k] != sid[k1] or k == k1 or nb[k1, 0] == k or nb[k1, 1] == k: continue
                d = _sd(cx, cy, seg[k])
                if d < G2: G2 = d
            G2 += e1
        for k in range(len(circ)):
            d = max(np.hypot(cx - circ[k, 0], cy - circ[k, 1]) - circ[k, 2], 0.)      # zero inside a disc
            if d < ds[cid[k]]: ds[cid[k]] = d
        a1 = 1e300; a2 = 1e300
        for k in range(nsol):
            if ds[k] < a1: a2 = a1; a1 = ds[k]
            elif ds[k] < a2: a2 = ds[k]
        sc = max(min(a1 + a2, G2) * beta, 2e-5)
        need = h > sc
        if not need:
            for k in range(len(corn)):
                d = np.hypot(cx - corn[k, 0], cy - corn[k, 1]); lim = max(d, eps * corn[k, 2])
                if h > 1.0 * lim: need = True; break
        if need and dep < maxd:
            q = h / 2
            for i in range(2):
                for j in range(2):
                    st[ns, 0] = x + i * q; st[ns, 1] = y + j * q; st[ns, 2] = q; st[ns, 3] = dep + 1; ns += 1
            continue
        if not incut:
            if nB >= cap: raise ValueError('box buffer')
            B[nB, 0] = x; B[nB, 1] = y; B[nB, 2] = h; nB += 1; continue
        # exact cut (few disc sides a box)
        n = 4; cur[0, 0] = x; cur[0, 1] = y; cur[1, 0] = x + h; cur[1, 1] = y; cur[2, 0] = x + h; cur[2, 1] = y + h; cur[3, 0] = x; cur[3, 1] = y + h
        for i in range(nd):
            j = (i + 1) % nd; n = _clip(cur, n, dom[i, 0], dom[i, 1], dom[j, 0], dom[j, 1], 1, tmp); cur[:n] = tmp[:n]
            if n < 3: break
        if n < 3: continue
        nl = 1; L[0, :n] = cur[:n]; nL[0] = n
        for c in range(nc):
            ne = off[c + 1] - off[c]; sep = False
            for i in range(ne):
                a = off[c] + i; b = off[c] + (i + 1) % ne; dx = V[b, 0] - V[a, 0]; dy = V[b, 1] - V[a, 1]; l = np.hypot(dx, dy)
                if l > 0 and (dx * (cy - V[a, 1]) - dy * (cx - V[a, 0])) / l < -hd: sep = True; break
            if sep: continue
            nm = 0
            for p in range(nl):
                n = nL[p]; cur[:n] = L[p, :n]
                for i in range(ne):
                    a = off[c] + i; b = off[c] + (i + 1) % ne; dx = V[b, 0] - V[a, 0]; dy = V[b, 1] - V[a, 1]; l = np.hypot(dx, dy)
                    if l == 0: continue
                    if (dx * (cy - V[a, 1]) - dy * (cx - V[a, 0])) / l > hd: continue
                    m = _clip(cur, n, V[a, 0], V[a, 1], V[b, 0], V[b, 1], -1, tmp)
                    if m >= 3 and _area(tmp, m) > 1e-15 * h * h:
                        if nm >= 900: raise ValueError('piece buffer')
                        M[nm, :m] = tmp[:m]; nM[nm] = m; nm += 1
                    n = _clip(cur, n, V[a, 0], V[a, 1], V[b, 0], V[b, 1], 1, tmp); cur[:n] = tmp[:n]
                    if n < 3: break
            nl = nm; L[:nm] = M[:nm]; nL[:nm] = nM[:nm]
        for p in range(nl):
            for i in range(1, nL[p] - 1):
                if nT >= cap: raise ValueError('triangle buffer')
                T[nT, 0] = L[p, 0, 0]; T[nT, 1] = L[p, 0, 1]; T[nT, 2] = L[p, i, 0]; T[nT, 3] = L[p, i, 1]; T[nT, 4] = L[p, i + 1, 0]; T[nT, 5] = L[p, i + 1, 1]; nT += 1
    return B[:nB].copy(), T[:nT].copy()


class Quad:
    """quadrature of the fluid, lattice box by lattice box."""
    def __init__(s, sc, h, n=8, beta=1., eps=.02, maxd=40, arc=1e-3):
        s.sc = sc; s.h = h; V = []; off = [0]; seg = []; sid = []; nbr = []; circ = []; cid = []; corn = []
        for k, q in enumerate(sc.solids):
            for c in q.conv: V.append(c); off.append(off[-1] + len(c))
            for l in q.lines: V.append(l); off.append(off[-1] + 2)
            base = sum(len(a) for a in seg)
            for p in q.outline:
                m = len(p); seg.append(np.hstack([p, np.roll(p, -1, 0)])); sid += [k] * m
                nbr += [(base + (i - 1) % m, base + (i + 1) % m) for i in range(m)]; base += m
            for l in q.lines: seg.append(l.reshape(1, 4)); sid.append(k); nbr.append((base, base)); base += 1
            for c in q.circ: circ.append(c); cid.append(k)
        S = np.vstack(seg) if seg else np.zeros((0, 4)); sid = np.array(sid, np.int64)
        for k, q in enumerate(sc.solids):
            for c in q.circ:
                def oth(p, k=k, c=c):
                    d = 1e300
                    if (sid != k).any(): d = segdist(p, S[sid != k]).min()
                    for kk, qq in enumerate(sc.solids):
                        for cc in qq.circ:
                            if cc != c: d = min(d, abs(np.hypot(p[0] - cc[0], p[1] - cc[1]) - cc[2]))
                    return d
                v, _ = discpoly(c[:2], c[2], oth, arc); V.append(v); off.append(off[-1] + len(v))
        for k in range(len(S)):          # corners, with the distance to the nearest other solid as their size
            p = S[k, :2]; o = 1e300
            if (sid != sid[k]).any(): o = segdist(p, S[sid != sid[k]]).min()
            far = [j for j in range(len(S)) if sid[j] == sid[k] and j != k and j != nbr[k][0]]
            if far: o = min(o, segdist(p, S[far]).min())
            for c in circ:
                o = min(o, abs(np.hypot(p[0] - c[0], p[1] - c[1]) - c[2]))
            corn.append((p[0], p[1], min(max(o, 1e-3 * h), h)))
            if nbr[k][0] == k: corn.append((S[k, 2], S[k, 3], min(max(o, 1e-3 * h), h)))
        for a, c in enumerate(circ):      # discs: their own size about the centre, the gap about each nearest point
            c = np.array(c); corn.append((c[0], c[1], .5 * c[2] / eps))
            for k in range(len(S)):
                if sid[k] == cid[a]: continue
                e = S[k, 2:] - S[k, :2]; t = np.clip(((c[:2] - S[k, :2]) @ e) / (e @ e), 0, 1); q = S[k, :2] + t * e; corn.append((*q, max(np.hypot(*(q - c[:2])) - c[2], 1e-5) / eps))
            for b, o in enumerate(circ):
                if b != a:
                    o = np.array(o); v = o[:2] - c[:2]; l = np.hypot(*v); q = c[:2] + v / l * c[2]; corn.append((*q, max(abs(l - c[2] - o[2]), 1e-5) / eps))
        s.V = np.vstack(V) if V else np.zeros((0, 2)); s.off = np.array(off, np.int64); s.seg = S; s.sid = sid
        s.nbr = np.array(nbr, np.int64).reshape(-1, 2); s.circ = np.array(circ, float).reshape(-1, 3); s.cid = np.array(cid, np.int64)
        s.corn = np.array(corn, float).reshape(-1, 3); s.beta, s.eps, s.maxd = beta, eps, maxd
        g, w = np.polynomial.legendre.leggauss(n); s.g = .5 * (g + 1); s.w = .5 * w
        A, Bq = np.meshgrid(s.g, s.g, indexing='ij'); s.qa = A.ravel(); s.qb = Bq.ravel(); s.qw = np.outer(s.w, s.w).ravel()
        lo = np.floor(sc.dom.min(0) / h - 1e-12).astype(int); hi = np.ceil(sc.dom.max(0) / h + 1e-12).astype(int); s.lo, s.hi = lo, hi

    def cell(s, i, j, raw=False):
        h = s.h
        B, T = boxes(i * h, j * h, h, s.sc.dom, s.V, s.off, 0, s.seg, s.sid, s.nbr, s.circ, s.cid, s.corn, s.beta, s.eps, s.maxd, 400000)
        if raw: return B, T
        P = []; W = []
        if len(B):
            P.append(np.c_[(B[:, 0:1] + B[:, 2:3] * s.qa).ravel(), (B[:, 1:2] + B[:, 2:3] * s.qb).ravel()]); W.append((B[:, 2:3] ** 2 * s.qw).ravel())
        if len(T):
            a = s.qa * (1 - s.qb); b = s.qa * s.qb      # collapsed at the first vertex
            e1 = T[:, 2:4] - T[:, :2]; e2 = T[:, 4:6] - T[:, :2]; J = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            P.append(np.c_[(T[:, 0:1] + e1[:, 0:1] * a + e2[:, 0:1] * b).ravel(), (T[:, 1:2] + e1[:, 1:2] * a + e2[:, 1:2] * b).ravel()])
            W.append((J[:, None] * s.qw * s.qa).ravel())
        if not P: return np.zeros((0, 2)), np.zeros(0)
        return np.vstack(P), np.concatenate(W)

    def cells(s):
        return [(i, j) for i in range(s.lo[0], s.hi[0]) for j in range(s.lo[1], s.hi[1])]
