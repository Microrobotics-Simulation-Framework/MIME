"""Curved bodies in 3-D from flat-triangle bodies only: each level is one fixed body cut exactly (w3, unchanged);
numbers of several levels are combined linearly so that the leading errors cancel.  Use: c3.py whole | cells BODY NPOSE"""
import sys
import numpy as np
import w3

N = w3.N


def subdiv(v, f, proj):
    v = [np.array(p) for p in v]; mid = {}; nf = []
    def m(a, b):
        key = (min(a, b), max(a, b))
        if key not in mid:
            v.append(proj(0.5 * (v[a] + v[b]))); mid[key] = len(v) - 1
        return mid[key]
    for (a, b, c) in f:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(v), np.array(nf)


CAP_R, CAP_L = 0.9, 1.2
ELL = np.array([2.5, 1.8, 1.3])
FIN = dict(a=1.0, t=0.15, half=1.5, twist=0.5)


def cap_proj(p):
    q = np.array([0.0, 0.0, min(max(p[2], -CAP_L), CAP_L)])
    d = p - q
    return q + CAP_R * d / np.linalg.norm(d)


def fin_mesh(level):
    a, t, half, tw = FIN['a'], FIN['t'], FIN['half'], FIN['twist']
    rho = (a * a + t * t) / (2 * t); al = np.arcsin(a / rho)
    nu, nz = 4 * 2 ** level, 6 * 2 ** level
    th1 = np.pi / 2 - al + 2 * al * np.arange(nu) / nu; th2 = 3 * np.pi / 2 - al + 2 * al * np.arange(nu) / nu
    P = np.concatenate((np.stack((rho * np.cos(th1), -(rho - t) + rho * np.sin(th1)), 1),
                        np.stack((rho * np.cos(th2), (rho - t) + rho * np.sin(th2)), 1)))
    M = len(P); v = []
    for q in range(nz + 1):
        z = -half + 2 * half * q / nz; cs, sn = np.cos(tw * z), np.sin(tw * z)
        v += [(cs * x - sn * y, sn * x + cs * y, z) for (x, y) in P]
    v += [(0, 0, -half), (0, 0, half)]; cb, ct = M * (nz + 1), M * (nz + 1) + 1
    f = []
    for q in range(nz):
        for m in range(M):
            A, B, C, D = q * M + m, q * M + (m + 1) % M, (q + 1) * M + (m + 1) % M, (q + 1) * M + m
            f += [(A, B, C), (A, C, D)]
    for m in range(M):
        f += [(cb, (m + 1) % M, m), (ct, nz * M + m, nz * M + (m + 1) % M)]
    area = 2 * (rho * rho * al - a * (rho - t))
    return np.array(v, float), np.array(f), area * 2 * half


def mesh(name, level):
    if name == 'sphere':
        v, f = w3.icosphere(level, 2.5); return v, f, 4 / 3 * np.pi * 2.5 ** 3
    if name == 'ellipsoid':
        v, f = w3.icosphere(level, 1.0); return v * ELL, f, 4 / 3 * np.pi * ELL.prod()
    if name == 'capsule':
        v, f = w3.icosphere(0, 1.0)
        v = np.array([cap_proj(p * np.array([CAP_R, CAP_R, CAP_R + CAP_L])) for p in v])
        for _ in range(level):
            v, f = subdiv(v, f, cap_proj)
        return v, f, np.pi * CAP_R ** 2 * 2 * CAP_L + 4 / 3 * np.pi * CAP_R ** 3
    return fin_mesh(level)


COMB = {'flat': (1.0,), 'two': (-1 / 3, 4 / 3), 'three': (1 / 45, -20 / 45, 64 / 45), 'wrong weights (control)': (-1.0, 2.0)}


def whole():
    for name, lmax in (('sphere', 6), ('ellipsoid', 6), ('capsule', 6), ('fin', 5)):
        vols = []; nt = []
        for l in range(lmax + 1):
            v, f, true = mesh(name, l); vols.append(w3.mesh_volume(v, f)); nt.append(len(f))
        for cn, wts in COMB.items():
            k = len(wts); errs = []
            for l in range(k - 1, lmax + 1):
                errs.append(sum(w * vols[l - k + 1 + q] for q, w in enumerate(wts)) / true - 1)
            print('C3W %-9s %-24s finest triangles %s : ' % (name, cn, nt[k - 1:]) + ' '.join('%.2e' % e for e in errs)
                  + ' | falls ' + ' '.join('%.1f' % (errs[q] / errs[q + 1]) for q in range(len(errs) - 1)))


# exact volume of a ball in a unit cell (z-slices are a disc in a rectangle: closed form; then quadrature between break points)
def Hh(a, rho):
    ac = np.clip(a, -rho, rho)
    return rho * rho * (np.pi / 2 + np.arcsin(ac / rho)) + ac * np.sqrt(rho * rho - ac * ac)


def Gq(a, b, rho):
    ins = a * a + b * b < rho * rho
    ac = np.clip(a, -rho, rho); bc = np.clip(b, -rho, rho)
    half = lambda u: 0.5 * (u * np.sqrt(rho * rho - u * u) + rho * rho * np.arcsin(u / rho))
    gin = np.pi * rho * rho / 4 + half(ac) + half(bc) + a * b
    if a >= 0 and b >= 0:
        gout = Hh(a, rho) + Hh(b, rho) - np.pi * rho * rho
    elif a < 0 and b < 0:
        gout = 0 * rho
    elif a >= 0:
        gout = Hh(b, rho)
    else:
        gout = Hh(a, rho)
    return np.where(ins, gin, gout)


def ball_cell(c, R, i, j, k, n):
    t, w = np.polynomial.legendre.leggauss(n); t = 0.5 * (t + 1); w = 0.5 * w
    x0, x1, y0, y1 = i - c[0], i + 1 - c[0], j - c[1], j + 1 - c[1]
    za, zb = max(k, c[2] - R), min(k + 1, c[2] + R)
    if zb <= za:
        return 0.0
    br = [za, zb]
    for d in [abs(x0), abs(x1), abs(y0), abs(y1)] + [np.hypot(p, q) for p in (x0, x1) for q in (y0, y1)]:
        if d < R:
            for s in (-1, 1):
                z = c[2] + s * np.sqrt(R * R - d * d)
                if za < z < zb:
                    br.append(z)
    br = np.unique(br); tot = 0.0
    for a, b in zip(br[:-1], br[1:]):
        z = a + (b - a) * (3 * t * t - 2 * t ** 3); ww = w * (b - a) * 6 * t * (1 - t)
        rho = np.sqrt(np.maximum(R * R - (z - c[2]) ** 2, 1e-300))
        A = Gq(x1, y1, rho) - Gq(x0, y1, rho) - Gq(x1, y0, rho) + Gq(x0, y0, rho)
        tot += np.sum(ww * A)
    return tot


def ball_cells(c, R, n):
    V = np.zeros((N, N, N))
    lo = np.floor(c - R).astype(int); hi = np.floor(c + R).astype(int)
    for i in range(lo[0], hi[0] + 1):
        for j in range(lo[1], hi[1] + 1):
            for k in range(lo[2], hi[2] + 1):
                V[i, j, k] = ball_cell(c, R, i, j, k, n)
    return V


def cells(name, npose, levels):
    rng = np.random.default_rng(5)
    U = np.array([0.5, 0.7, -0.6]); U /= np.linalg.norm(U); E = 1e-30
    M = {l: mesh(name, l) for l in levels}
    sets = [('flat', levels[-1:]), ('two', levels[-2:]), ('three', levels[-3:]), ('flat', levels[-2:-1]), ('two', levels[-3:-1]), ('three', levels[-4:-1])]
    acc = {}
    for p in range(npose):
        c = 7 + rng.uniform(-.5, .5, 3)
        Q = np.eye(3) if name == 'sphere' else w3.rot(rng.normal(size=3), rng.uniform(0, 6.28))
        G = {l: w3.Geo3(M[l][0], M[l][1], c, Q) for l in levels}
        GU = {l: w3.Geo3(M[l][0], M[l][1], c, Q, dU=U) for l in levels} if p == 0 else None
        ex = None
        if name == 'sphere':
            ex = ball_cells(c, 2.5, 24); ex2 = ball_cells(c, 2.5, 14)
            print('C3C sphere pose %d: exact cell volumes, own error (14 against 24 points an interval) %.1e ; sum against the ball %.1e'
                  % (p, np.abs(ex - ex2).max(), ex.sum() - 4 / 3 * np.pi * 2.5 ** 3))
        for cn, ls in sets:
            if len(ls) != len(COMB[cn]) or len(ls) == 0:
                continue
            wts = COMB[cn]
            V = [sum(w * G[l].V[a].real for w, l in zip(wts, ls)) for a in range(3)]
            dry = [sum(w * G[l].dry[a].real for w, l in zip(wts, ls)) for a in range(3)]
            cut = np.any([G[l].cut for l in ls], 0)
            pts = sum(G[l].nvert for l in ls)[cut]
            r = acc.setdefault((cn, tuple(ls)), dict(clo=0.0, neg=0, ncut=0, least=0.0, err=0.0, errsum=0.0, pmean=[], pmax=0, rate=0.0, tot=0.0, negface=0, nface=0))
            r['clo'] = max(r['clo'], np.abs(V[0] - V[1]).max(), np.abs(V[0] - V[2]).max())
            negc = (V[0] < -1e-12) | (V[0] > 1 + 1e-12)
            for a in range(3):
                negc |= (dry[a] < -1e-12) | (dry[a] > 1 + 1e-12)
                r['least'] = min(r['least'], dry[a].min(), (1 - dry[a]).min())
            r['neg'] += int(negc.sum()); r['ncut'] += int(cut.sum())
            r['least'] = min(r['least'], V[0].min(), (1 - V[0]).min())
            r['pmean'].append(pts.mean()); r['pmax'] = max(r['pmax'], int(pts.max()))
            r['tot'] = max(r['tot'], abs(V[0].sum() / M[ls[0]][2] - 1))
            if ex is not None:
                r['err'] = max(r['err'], np.abs(V[0] - ex).max()); r['errsum'] += np.abs(V[0] - ex)[cut].mean() / npose
            if GU is not None:
                rate = sum(w * GU[l].V[0].imag / E for w, l in zip(wts, ls)); flux = sum(w * G[l].flux(U, 0 * U) for w, l in zip(wts, ls))
                r['rate'] = max(r['rate'], np.abs(rate - flux).max())
    for (cn, ls), r in acc.items():
        print('C3C %-9s %-5s levels %s triangles %s | whole volume error %.2e | worst cell error %.2e mean %.2e | closure %.1e | rate - flux %.1e | cells with a negative piece or face %d of %d cut cells, least number %.1e | points a cut cell mean %.0f max %d'
              % (name, cn, list(ls), [len(M[l][1]) for l in ls], r['tot'], r['err'], r['errsum'], r['clo'], r['rate'], r['neg'], r['ncut'], r['least'], np.mean(r['pmean']), r['pmax']))


def ball_faces(c, R, ax):
    """Dry area of the lower face of every cell across ax: a disc in a rectangle, closed form."""
    o1, o2 = (ax + 1) % 3, (ax + 2) % 3
    D = np.zeros((N, N, N))
    for i in range(N):
        h2 = R * R - (i - c[ax]) ** 2
        if h2 <= 0:
            continue
        rho = np.sqrt(h2)
        for j in range(int(np.floor(c[o1] - rho)), int(np.floor(c[o1] + rho)) + 1):
            for k in range(int(np.floor(c[o2] - rho)), int(np.floor(c[o2] + rho)) + 1):
                x0, x1, y0, y1 = j - c[o1], j + 1 - c[o1], k - c[o2], k + 1 - c[o2]
                idx = [0, 0, 0]; idx[ax] = i; idx[o1] = j; idx[o2] = k
                D[tuple(idx)] = Gq(x1, y1, rho) - Gq(x0, y1, rho) - Gq(x1, y0, rho) + Gq(x0, y0, rho)
    return D


def ball_all(c, R, n):
    """Cell volumes by slices across each of the three axes (three independent numbers), and the wall's area vectors from the faces."""
    V = []
    for ax in range(3):
        p = [(ax + 1) % 3, (ax + 2) % 3, ax]                 # slices across ax: put ax last
        Vp = ball_cells(np.asarray(c)[p], R, n)
        V.append(np.transpose(Vp, np.argsort(p)))
    S = []
    for ax in range(3):
        D = ball_faces(c, R, ax)
        up = np.concatenate((np.take(D, range(1, N), ax), np.zeros_like(np.take(D, [0], ax))), ax)
        S.append(D - up)
    return V, S


def ball(npose, n, h=1e-3):
    R = 2.5; rng = np.random.default_rng(9)
    U = np.array([0.5, 0.7, -0.6]); U /= np.linalg.norm(U)
    cases = [(7 + rng.uniform(-.5, .5, 3), 'random') for _ in range(npose)]
    for dl in (1e-2, 1e-4, 1e-6, 1e-8):
        c = 7 + rng.uniform(-.4, .4, 3); c[0] = 10.0 + dl - R; cases.append((c, 'cap %g over a plane' % dl))
    out = {}
    for c, tag in cases:
        V, S = ball_all(c, R, n)
        V2, _ = ball_all(c, R, n + 12)
        clo = max(np.abs(V[0] - V[1]).max(), np.abs(V[0] - V[2]).max())
        own = np.abs(V[0] - V2[0]).max()
        dV = sum(w * ball_all(c + q * h * U, R, n)[0][0] for q, w in ((-2, 1 / 12), (-1, -8 / 12), (1, 8 / 12), (2, -1 / 12))) / h
        flux = sum(U[a] * S[a] for a in range(3))
        key = 'random' if tag == 'random' else tag
        r = out.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0, 0])
        mm = np.abs(dV - flux)[np.abs(flux) > 0]; r[4] += int((mm > 1e-8).sum()); r[5] += len(mm)
        r[0] = max(r[0], clo); r[1] = max(r[1], own); r[2] = max(r[2], np.abs(dV - flux).max()); r[3] = max(r[3], abs(V[0].sum() - 4 / 3 * np.pi * R ** 3))
    for k, r in out.items():
        print('C3B ball, %d points an interval, %s: volumes by slices across x, y, z differ %.1e | against %d points %.1e | rate (difference quotient, step %g) - flux from closed-form faces: worst %.1e, cells over 1e-8: %d of %d | sum against the ball %.1e'
              % (n, k, r[0], n + 12, r[1], h, r[2], r[4], r[5], r[3]))


if __name__ == '__main__':
    if sys.argv[1] == 'whole':
        whole()
    elif sys.argv[1] == 'ball':
        ball(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3)
    else:
        cells(sys.argv[2], int(sys.argv[3]), [int(q) for q in sys.argv[4].split(',')])
