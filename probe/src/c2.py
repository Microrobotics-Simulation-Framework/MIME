"""2-D cut pieces of a unit cell: strip rules, their boundary numbers, and closure sums.
Fluid: inside the cavity ellipse (if any), outside every body ellipse. Lines run along y."""
import numpy as np
from numpy.polynomial import legendre as Lg


def gauss01(n):
    x, w = Lg.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


def lobatto01(d):
    """d + 1 Gauss-Lobatto nodes on [0, 1]."""
    if d == 1:
        return np.array([0.0, 1.0])
    c = np.zeros(d + 1)
    c[d] = 1
    r = np.real(Lg.legroots(Lg.legder(c)))
    return 0.5 * (np.concatenate([[-1.0], np.sort(r), [1.0]]) + 1)


def lobatto_w(d):
    """weights of the d + 1 Gauss-Lobatto nodes on [0, 1]."""
    x = 2 * lobatto01(d) - 1
    c = np.zeros(d + 1)
    c[d] = 1
    return 1.0 / (d * (d + 1) * Lg.legval(x, c)**2)


def interp_mats(xn, xg):
    """values at xg, and derivatives at xg, of the polynomial through values at xn (both on [0, 1])."""
    d = len(xn) - 1
    V = Lg.legvander(2 * xn - 1, d)
    Vg = Lg.legvander(2 * xg - 1, d)
    Dg = np.stack([2 * Lg.legval(2 * xg - 1, Lg.legder(np.eye(d + 1)[j])) * np.ones(len(xg)) for j in range(d + 1)], 1)
    Vi = np.linalg.inv(V)
    return Vg @ Vi, Dg @ Vi


class Ell:
    def __init__(self, c, a, b, phi=0.0):
        self.c = np.asarray(c, float)
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        self.Q = R @ np.diag([1 / a**2, 1 / b**2]) @ R.T
        self.Qi = np.linalg.inv(self.Q)

    def line(self, x):
        """lower and upper y on the vertical line at x (nan if missed)."""
        Q, dx = self.Q, np.asarray(x, float) - self.c[0]
        disc = (Q[0, 1] * dx)**2 - Q[1, 1] * (Q[0, 0] * dx**2 - 1)
        with np.errstate(invalid='ignore'):
            r = np.sqrt(disc)
        m = -Q[0, 1] * dx / Q[1, 1] + self.c[1]
        return m - r / Q[1, 1], m + r / Q[1, 1]

    def hline(self, y):
        Q, dy = self.Q, y - self.c[1]
        disc = (Q[0, 1] * dy)**2 - Q[0, 0] * (Q[1, 1] * dy**2 - 1)
        if disc <= 0:
            return []
        r, m = np.sqrt(disc), -Q[0, 1] * dy / Q[0, 0] + self.c[0]
        return [m - r / Q[0, 0], m + r / Q[0, 0]]

    def xext(self):
        v = self.Qi[:, 0] / np.sqrt(self.Qi[0, 0])
        return [self.c - v, self.c + v]

    def slope(self, x, y):
        g = (np.stack([x, y], -1) - self.c) @ self.Q
        with np.errstate(divide='ignore', invalid='ignore'):
            return -g[..., 0] / g[..., 1]

    def inside(self, p):
        d = np.asarray(p) - self.c
        return d @ self.Q @ d < 1


def panels(bodies, cavity, feet=False):
    """break points of the cell in x, and between them the wet stretches of the lines, each between two curves.
    feet: also break at the foot of every wall's highest and lowest point (where it would first touch a line y = const)."""
    ells = list(bodies) + ([cavity] if cavity is not None else [])
    br = [(0.0, None), (1.0, None)]
    for k, e in enumerate(ells):
        for p in e.xext():
            if 0 < p[0] < 1:
                br.append((float(p[0]), ('E', k, float(p[1]))))
        if feet:
            v = e.Qi[:, 1] / np.sqrt(e.Qi[1, 1])
            for p in (e.c - v, e.c + v):
                if 0 < p[0] < 1:
                    br.append((float(p[0]), ('Y', k, float(p[1]))))
        for y0 in (0.0, 1.0):
            for x in e.hline(y0):
                if 0 < x < 1:
                    br.append((float(x), ('X', k, y0)))
    br.sort(key=lambda t: t[0])
    out = []
    for (xa, ta), (xb, tb) in zip(br[:-1], br[1:]):
        if not xb > xa:
            continue
        xm = 0.5 * (xa + xb)
        seg = [(0.0, ('c', 0), 1.0, ('c', 1))]
        for k, e in enumerate(ells):
            l, u = e.line(xm)
            new = []
            cav = cavity is not None and k == len(ells) - 1
            for A, ia, B, ib in seg:
                if cav:
                    if np.isnan(l) or u <= A or l >= B:
                        continue
                    new.append((max(A, l), ('e', k, 0) if l > A else ia, min(B, u), ('e', k, 1) if u < B else ib))
                elif np.isnan(l) or u <= A or l >= B:
                    new.append((A, ia, B, ib))
                else:
                    if l > A:
                        new.append((A, ia, l, ('e', k, 0)))
                    if u < B:
                        new.append((u, ('e', k, 1), B, ib))
            seg = new
        for A, ia, B, ib in seg:
            out.append(dict(xa=xa, xb=xb, ta=ta, tb=tb, lo=ia, hi=ib))
    return out, ells


def curve(ells, cid, x, tags):
    """heights of curve cid at x (array); tags: for each x None or the break record that fixes the value there."""
    if cid[0] == 'c':
        return np.full(len(x), float(cid[1]))
    e = ells[cid[1]]
    Q, dx = e.Q, x - e.c[0]
    disc = np.maximum((Q[0, 1] * dx)**2 - Q[1, 1] * (Q[0, 0] * dx**2 - 1), 0.0)
    y = -Q[0, 1] * dx / Q[1, 1] + e.c[1] + (2 * cid[2] - 1) * np.sqrt(disc) / Q[1, 1]
    for i, t in enumerate(tags):
        if t is None or t[1] != cid[1] or t[0] == 'Y':
            continue
        if t[0] == 'E':
            y[i] = t[2]
        else:
            l, u = e.line(x[i])
            if (abs(u - t[2]) < abs(l - t[2])) == (cid[2] == 1):
                y[i] = t[2]
    return y


FLAT = (lambda s: s * s * (3 - 2 * s), lambda s: 6 * s * (1 - s))
FLAT4 = (lambda s: s**4 * (35 - 84 * s + 70 * s**2 - 20 * s**3), lambda s: 140 * s**3 * (1 - s)**3)
PLAIN = (lambda s: s, lambda s: np.ones_like(s))
MAPS = {False: PLAIN, True: FLAT, 2: FLAT, 4: FLAT4, 0: PLAIN}
G8 = gauss01(8)


def rule_panel(ells, p, kind, n, d=None, ns=None, flat=True, shift=None):
    """one panel's numbers, in coordinates about the panel's own corner (returned last).
    kind 'true': heights and slopes of the true wall at the Gauss places (wall = line ends).
    kind 'body': both curves are the polynomials through d + 1 wall points; slopes of those polynomials.
    kind 'root': one curve is that polynomial (a face line stays exact), the height is the SQUARE of the polynomial
                 through the roots of the true heights: never negative.
    returns volume points, weights, boundary points, vector weights (normal out of the fluid), end heights, corner.
    shift = (which curve 0/1, node, size): moves one wall number in the WALL rule only (the planted error)."""
    xa, xb = p['xa'], p['xb']
    L = xb - xa
    f, df = MAPS[flat]
    ends = np.array([xa, xb])
    he = [curve(ells, p[c], ends, [p['ta'], p['tb']]) for c in ('lo', 'hi')]
    oy = he[0][0]
    he = [h - oy for h in he]
    wall = [p[c][0] == 'e' for c in ('lo', 'hi')]
    if kind == 'true':
        s, ws = gauss01(n)
        xr = L * f(s)
        Ha = [curve(ells, p[c], xa + xr, [None] * n) for c in ('lo', 'hi')]
        H = [h - oy for h in Ha]
        S = [ells[p[c][1]].slope(xa + xr, h) * L * df(s) if wl else np.zeros(n) for c, h, wl in zip(('lo', 'hi'), Ha, wall)]
        Hw = [h.copy() for h in H]
        if shift is not None:
            Hw[shift[0]][shift[1] % n] += shift[2]
    else:
        sn = lobatto01(d)
        s, ws = gauss01(ns)
        xr = L * f(s)
        I, D = interp_mats(sn, s)
        xn = xa + L * f(sn)
        xn[0], xn[-1] = xa, xb
        Hn = [curve(ells, p[c], xn, [p['ta']] + [None] * (d - 1) + [p['tb']]) - oy for c in ('lo', 'hi')]
        for c in (0, 1):
            Hn[c][0], Hn[c][-1] = he[c][0], he[c][1]

        def build(Hn):
            if kind in ('body', 'node'):
                return [I @ h for h in Hn], [D @ h for h in Hn]
            base = 0 if not wall[0] or wall[1] else 1               # the curve kept as it is: a face line, else the lower wall
            g = np.maximum(Hn[1] - Hn[0], 0.0)
            b, db = I @ Hn[base], D @ Hn[base]
            if kind == 'root':
                rho = np.sqrt(g)
                r, dr = I @ rho, D @ rho
                gg, dg = r * r, 2 * r * dr
            else:
                # the zero ends of the height are taken out as a factor: s (the two branches of ONE wall closing) or s^2 (a wall
                # meeting a face line, with x like s^2); 'rootc': times the SQUARE of a polynomial; 'fact': times a polynomial
                def expo(tag, g0):
                    if g0 != 0:
                        return 0
                    if kind == 'rootc':
                        return 1 if tag is not None and tag[0] == 'E' else 0
                    return 1 if tag is not None and tag[0] == 'E' else 2
                ea, eb = expo(p['ta'], g[0]), expo(p['tb'], g[-1])
                keep = np.ones(d + 1, bool)
                keep[0], keep[-1] = ea == 0, eb == 0
                ph = lambda t: t**ea * (1 - t)**eb
                dph = lambda t: (ea * t**max(ea - 1, 0) if ea else 0.0) * (1 - t)**eb - t**ea * (eb * (1 - t)**max(eb - 1, 0) if eb else 0.0)
                I2, D2 = interp_mats(sn[keep], s)
                if kind == 'rootc':
                    rho = np.sqrt(g[keep] / ph(sn[keep]))
                    r, dr = I2 @ rho, D2 @ rho
                    gg, dg = ph(s) * r * r, dph(s) * r * r + ph(s) * 2 * r * dr
                else:
                    gam = g[keep] / ph(sn[keep])
                    r, dr = I2 @ gam, D2 @ gam
                    gg, dg = ph(s) * r, dph(s) * r + ph(s) * dr
            return ([b, b + gg], [db, db + dg]) if base == 0 else ([b - gg, b], [db - dg, db])
        H, _ = build(Hn)
        Hnw = [h.copy() for h in Hn]
        if shift is not None:
            Hnw[shift[0]][1 + shift[1] % (d - 1)] += shift[2]
        Hw, S = build(Hnw)                                         # heights and d height / d s, as the wall rule holds them
    wx = L * df(s) * ws                                           # dx at each line
    g, wg = gauss01(n)
    if kind == 'node':                                             # the lines stand ON the wall points: every height is a true height
        wl = lobatto_w(d)
        hgt = Hn[1] - Hn[0]
        P = np.stack([np.repeat(L * f(sn), n), (Hn[0][:, None] + hgt[:, None] * g).ravel()], 1)
        W = ((L * df(sn) * wl)[:, None] * hgt[:, None] * wg).ravel()
    else:
        hgt = H[1] - H[0]
        P = np.stack([np.repeat(xr, n), (H[0][:, None] + hgt[:, None] * g).ravel()], 1)
        W = (wx[:, None] * hgt[:, None] * wg).ravel()
    BP, BN = [], []
    for c, sg in ((0, -1.0), (1, 1.0)):
        if wall[c]:                                                # wall: n dl = sg (-dh, dx)
            BP.append(np.stack([xr, Hw[c]], 1))
            BN.append(sg * np.stack([-S[c] * ws, wx], 1))
        else:                                                      # a face line of the cell: exact, 8 points
            BP.append(np.stack([L * G8[0], np.full(8, float(p[('lo', 'hi')[c]][1]) - oy)], 1))
            BN.append(np.stack([np.zeros(8), sg * L * G8[1]], 1))
    for i, sg in ((0, -1.0), (1, 1.0)):                             # the panel's two ends (kept for cell sides; inner ones cancel)
        a, b = he[0][i], he[1][i]
        BP.append(np.stack([np.full(8, i * L), a + (b - a) * G8[0]], 1))
        BN.append(np.stack([sg * (b - a) * G8[1], np.zeros(8)], 1))
    return P, W, BP, BN, [h + oy for h in he], np.array([xa, oy])


MONO = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]


def bits(pan, he):
    """groups of panels that touch through a stretch of positive length at a shared break."""
    par = list(range(len(pan)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, p in enumerate(pan):
        for j, q in enumerate(pan):
            if p['xb'] == q['xa'] and max(he[i][0][1], he[j][0][0]) < min(he[i][1][1], he[j][1][0]):
                par[find(i)] = find(j)
    return [find(i) for i in range(len(pan))]


def closure(bodies, cavity, kind, n, d=None, ns=None, flat=True, plant=None, rng=None):
    """for every bit of the cell: size, boundary length, closure sums by degree (0..3) over the boundary length,
    least weight over the mean weight, volume. plant = size: one wall number of the bit is moved in the wall rule."""
    pan, ells = panels(bodies, cavity)
    if not pan:
        return []
    R = [rule_panel(ells, p, kind, n, d, ns, flat) for p in pan]
    grp = bits(pan, [r[4] for r in R])
    out = []
    for gid in sorted(set(grp)):
        ii = [i for i in range(len(pan)) if grp[i] == gid]
        W = np.concatenate([R[i][1] for i in ii])
        c = R[ii[0]][5]                                            # the bit's own corner: every number is measured from it
        off = {i: R[i][5] - c for i in ii}
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for i in ii:
            for B in [R[i][0]] + R[i][2]:
                lo, hi = np.minimum(lo, B.min(0) + off[i]), np.maximum(hi, B.max(0) + off[i])
        Lb = np.linalg.norm(hi - lo)
        if not Lb > 0:
            continue
        RR = {i: R[i] for i in ii}
        planted = False
        if plant is not None:
            walls = [(i, cc) for i in ii for cc in (0, 1) if pan[i][('lo', 'hi')[cc]][0] == 'e']
            if walls:
                i, cc = walls[rng.integers(len(walls))]
                RR[i] = rule_panel(ells, pan[i], kind, n, d, ns, flat, shift=(cc, int(rng.integers(64)), plant * Lb * (1 if rng.integers(2) else -1)))
                planted = True
        S = np.zeros((len(MONO), 2))
        per = 0.0
        for i in ii:
            Pv, Wv, BP, BN = RR[i][:4]
            xi = (Pv + off[i]) / Lb
            for m, (a, b) in enumerate(MONO):
                if a:
                    S[m, 0] -= (Wv * a * xi[:, 0]**(a - 1) * xi[:, 1]**b).sum() / Lb
                if b:
                    S[m, 1] -= (Wv * b * xi[:, 0]**a * xi[:, 1]**(b - 1)).sum() / Lb
            for q, (B, N) in enumerate(zip(BP, BN)):
                if q >= 2:                                         # an end: keep only the cell's sides
                    x_end = pan[i]['xa'] if q == 2 else pan[i]['xb']
                    if x_end not in (0.0, 1.0):
                        continue
                xi = (B + off[i]) / Lb
                per += np.abs(N).sum() if q >= 2 or pan[i][('lo', 'hi')[q]][0] == 'c' else np.hypot(N[:, 0], N[:, 1]).sum()
                for m, (a, b) in enumerate(MONO):
                    S[m] += (xi[:, 0]**a * xi[:, 1]**b) @ N
        # inner ends between panels of one bit: they cancel only if both sides hold the same numbers; add them to see
        for i in ii:
            for q, x_end, sg in ((2, pan[i]['xa'], -1), (3, pan[i]['xb'], 1)):
                if x_end in (0.0, 1.0):
                    continue
                B, N = RR[i][2][q], RR[i][3][q]
                xi = (B + off[i]) / Lb
                for m, (a, b) in enumerate(MONO):
                    S[m] += (xi[:, 0]**a * xi[:, 1]**b) @ N
        deg = np.array([a + b for a, b in MONO])
        cl = [float(np.abs(S[deg == k]).max() / per) for k in range(4)]
        out.append(dict(L=float(Lb), per=float(per), cl=cl, wmin=float(W.min() / np.abs(W).mean()), vol=float(W.sum()),
                        npan=len(ii), npts=len(W), planted=planted))
    return out
