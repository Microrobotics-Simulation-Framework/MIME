"""Fitted finite elements (fem.py) with a mirror plane x = xp (the left half is solved; the second body is the mirror image of the first) and with a finned screw in a round-ended tube.
python fem2.py SCENE nt nr out.npz [steps]      ball at a wall (fall, graze, slide), mirrored balls (close, drift)
python fem2.py exact nt nr                      mirrored balls in a round room against the exact sums
python fem2.py screw nt nr p turn out.npz       screw at rest: whole matrix, torque, thrust, flow"""
import sys, time, json, numpy as np, scipy.sparse as sp
import fem
np.seterr(all='ignore')
from fem import FM, surf, grade, shp2, Chol, P0
from scenes2 import *
OLD = '--old' in sys.argv; sys.argv = [a for a in sys.argv if a != '--old']                      # --old: the mesh of fem.py, whose edges miss the room's edges
MIR = np.array([-1., 1, 1]); MIT = np.array([1., -1, -1])


class Geo2(fem.Geo):
    """ball (radius a) at c in a box or round room; xp: the mirror plane, room to its left"""
    def __init__(s, body, c, V, w, room, xp=None):
        s.c = np.array(c, float); s.V, s.w = np.array(V, float), np.array(w, float); s.Q = np.eye(3); s.inn = ('ball', body['rad']) if body['kind'] == 'ball' else ('box', np.array(body['half'], float)); s.xp = xp; s.out = 'gen'; s.kind = room['kind']
        if s.kind == 'box': s.D = np.r_[np.array(room['hi']) - s.c, s.c - np.array(room['lo'])]
        else: s.o = s.c - np.array(room['cen'], float); s.R = room['rad']
        if xp is not None and s.kind == 'box': s.D[0] = xp - s.c[0]
    def cand(s, p, dp):
        """1 / scale to each wall, (n, m) and derivatives (n, k, m); the mirror plane is column 0"""
        if s.kind == 'box': return np.concatenate([p, -p], 1) / s.D, np.concatenate([dp, -dp], 2) / s.D
        a = (p * p).sum(1); h = p @ s.o; k = s.o @ s.o - s.R ** 2; q = np.sqrt(h * h - a * k); l = (q - h) / a; w = 2 * (a * l + h); dl = -(2 * (l * l)[:, None] * np.einsum('nkj,nj->nk', dp, p) + 2 * l[:, None] * (dp @ s.o)) / w[:, None]; d = s.xp - s.c[0]
        return np.stack([p[:, 0] / d, 1 / l], 1), np.stack([dp[:, :, 0] / d, -dl / (l * l)[:, None]], 2)
    def lam(s, p, dp, b):
        P = P0 / (1.01 - b); dP = P * P / P0; A, dA = s.cand(p, dp); A = np.maximum(A, 0); M = A.max(1); X = A / M[:, None]; Y = X ** P[:, None]; S = Y.sum(1); i = M * S ** (1 / P); l = 1 / i
        di = (S ** (1 / P - 1))[:, None] * np.einsum('ni,nki->nk', X ** (P[:, None] - 1), dA); ib = i * (-np.log(S) / P ** 2 + (Y * np.log(np.maximum(X, 1e-300))).sum(1) / (S * P)) * dP; return l, -l[:, None] ** 2 * di, -l * l * ib
    def slip(s, M):
        """outer nodes on the mirror plane"""
        if s.xp is None: return np.zeros(M.ns, bool)
        f, u, v = M.sf; F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; p = surf(s.inn, (C, F[:, :2]))[0]; A = s.cand(p, np.zeros((len(p), 1, 3)))[0]; return A[:, 0] > A[:, 1:].max(1) * (1 + 1e-9)


class Geo3(Geo2):
    """ball in a box room (or in half a round room, centre 0, plane x = 0) with the mesh's edges ON the room's edges: cube point -> room point (each axis by its own stretch) -> straight to the ball's centre"""
    B = 2.
    def __init__(s, body, c, V, w, room, xp=None):
        Geo2.__init__(s, body, c, V, w, room, xp); s.a = body['rad']
        if s.kind == 'box': s.hi, s.lo = s.D[:3], s.D[3:]
    def outer(s, C, dC):
        """C (n, 3) on the cube, dC (n, k, 3) -> room point minus centre, derivatives"""
        B = s.B; g = np.sinh(B * C) / np.sinh(B); dg = B * np.cosh(B * C) / np.sinh(B)
        if s.kind == 'box': k = np.where(C > 0, s.hi, s.lo); return g * k, dC * (dg * k)[:, None]
        q = g.copy(); dq = dC * dg[:, None]; q[:, 0] = (C[:, 0] - 1) / 2; dq[:, :, 0] = dC[:, :, 0] / 2; k = np.pi / 4; pl = C[:, 0] > 1 - 1e-12                       # half cube -> half ball
        T = np.tan(k * q); dT = k * (1 + T * T)[:, None] * dq; n = np.sqrt((T * T).sum(1)); o = T / n[:, None]; do = dT / n[:, None, None] - np.einsum('ni,nj,nkj->nki', T, T, dT) / (n ** 3)[:, None, None]
        u, v = q[:, 1], q[:, 2]; c = np.cos(k); cu, su, cv, sv = np.cos(k * u), np.sin(k * u), np.cos(k * v), np.sin(k * v); o[pl] = np.stack([0 * u, u * cv + su - u * c, sv + v * cu - v * c], 1)[pl]; yu, yv, zu, zv = cv + k * cu - c, -k * u * sv, -k * v * su, k * cv + cu - c
        do[pl] = np.stack([0 * dq[:, :, 0], yu[:, None] * dq[:, :, 1] + yv[:, None] * dq[:, :, 2], zu[:, None] * dq[:, :, 1] + zv[:, None] * dq[:, :, 2]], 2)[pl]; return s.R * o - s.c, s.R * do
    def map(s, f, u, v, b, jac=True):
        F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; Y, dY = s.outer(C, F[:, :2]); L = np.sqrt((Y * Y).sum(1)); n = Y / L[:, None]; r = s.a + b * (L - s.a); X = s.c + r[:, None] * n
        if not jac: return X
        dL = np.einsum('nki,ni->nk', dY, n); dn = (dY - dL[..., None] * n[:, None]) / L[:, None, None]; return X, np.concatenate([r[:, None, None] * dn + (b[:, None] * dL)[..., None] * n[:, None], ((L - s.a)[:, None] * n)[:, None]], 1)
    def find(s, X):
        y = X - s.c; q = np.where(y > 0, y / s.hi, -y / s.lo); m = q.max(1); g = y / m[:, None] / np.where(y > 0, s.hi, s.lo); C = np.arcsinh(np.clip(g, -1, 1) * np.sinh(s.B)) / s.B; r = np.sqrt((y * y).sum(1)); f = np.einsum('kj,nj->nk', FM[:, 2], C).argmax(1); return f, np.einsum('nj,nj->n', FM[f, 0], C), np.einsum('nj,nj->n', FM[f, 1], C), np.clip((r - s.a) / (r / m - s.a), 0, 1)
    def slip(s, M):
        if s.xp is None: return np.zeros(M.ns, bool)
        f, u, v = M.sf; F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; return (C[:, 0] > 1 - 1e-12) & (np.abs(C[:, 1:]).max(1) < 1 - 1e-12)


class Geo4(Geo2):
    """box body in a box room: cube point -> point of the body and point of the room (edges on edges), straight between"""
    def map(s, f, u, v, b, jac=True):
        F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; k = np.where(C > 0, s.D[:3], s.D[3:]); m = s.inn[1] + b[:, None] * (k - s.inn[1]); X = s.c + m * C
        return (X, np.concatenate([F[:, :2] * m[:, None], ((k - s.inn[1]) * C)[:, None]], 1)) if jac else X
    def find(s, X):
        y = X - s.c; h = s.inn[1]; k = np.where(y > 0, s.D[:3], s.D[3:]); a = np.abs(y); b = np.max((a - h) / (k - h), 1); lo, hi = np.zeros(len(y)), np.ones(len(y))      # the shell's b: largest |y| / m(b) = 1; each axis is monotone
        b = np.clip(b, 0, 1); C = y / (h + b[:, None] * (k - h)); C = C / np.maximum(np.abs(C).max(1), 1e-300)[:, None]; f = np.einsum('kj,nj->nk', FM[:, 2], C).argmax(1); return f, np.einsum('nj,nj->n', FM[f, 0], C), np.einsum('nj,nj->n', FM[f, 1], C), b
    def slip(s, M): return Geo3.slip(s, M)


class Screw:
    """screw in its tube, axis z, centre 0; the mesh follows straight lines from the screw's surface to the tube's at equal angle. turn: the screw's own angle"""
    def __init__(s, sh, turn, V=(0, 0, 0), w=(0, 0, 1.)):
        s.h = sh; s.t = turn; s.c = np.zeros(3); s.V, s.w = np.array(V, float), np.array(w, float); s.inn = ('screw', 0); l = sh['l']; s.A = l + .3 * np.pi; s.Bb = l + sh['r0'] * np.pi / 2 - s.A; s.Bv = l + sh['R'] * np.pi / 2 - s.A
        x = (np.arange(4000) + .5) / 4000 * 2 - 1; g, wg = np.polynomial.legendre.leggauss(64); z = np.linspace(-l - sh['r0'], l + sh['r0'], 4001); zm = (z[1:] + z[:-1]) / 2; ar = 0.
        for q in range(256):
            ph = 2 * np.pi * q / 256; f = np.clip(zm, -l, l); r = np.where(np.abs(zm) > l, np.sqrt(np.maximum(sh['r0'] ** 2 - (zm - f) ** 2, 0)), s.rad(f, ph)); ar += (r * r / 2).sum() * (z[1] - z[0]) * 2 * np.pi / 256
        s.vb = ar
    def rad(s, f, th): h = s.h; return h['r0'] + h['a'] * (1 - (f / h['l']) ** 4) ** 2 * ((1 + np.cos(th - s.t - 2 * np.pi * f / h['pitch'])) / 2) ** h['p']
    def prof(s, la, th, B, vessel):
        """point (r, z) of the outline and derivatives by la, th"""
        h = s.h; l = h['l']; x = la / (np.pi / 2); sg = s.A * x + B * x ** 5; ds = (s.A + 5 * B * x ** 4) / (np.pi / 2); R0 = h['R'] if vessel else h['r0']; f = np.clip(sg, -l, l); on = np.abs(sg) < l; mu = (sg - f) / R0; c, S = np.cos(mu), np.sin(mu); r = R0 * c; z = f + R0 * S; rl = np.where(on, 0, -S * ds); zl = np.where(on, ds, c * ds); rt = 0 * r
        if not vessel:
            T = (1 - (f / l) ** 4); k = 2 * np.pi / h['pitch']; q = th - s.t - k * f; g = (1 + np.cos(q)) / 2; p = h['p']; G = g ** p; dG = -p * g ** (p - 1) * np.sin(q) / 2; r = r + np.where(on, h['a'] * T * T * G, 0); rt = np.where(on, h['a'] * T * T * dG, 0); rl = rl + np.where(on, h['a'] * (T * T * dG * -k - 8 * T * f ** 3 / l ** 4 * G) * ds, 0)
        return r, z, rl, zl, rt
    def map(s, f, u, v, b, jac=True):
        F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; n, dn = surf(('ball', 1.), (C, F[:, :2])); rr = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-300); la = np.arctan2(n[:, 2], rr); th = np.arctan2(n[:, 1], n[:, 0]); er = np.stack([np.cos(th), np.sin(th), 0 * th], 1); et = np.stack([-np.sin(th), np.cos(th), 0 * th], 1)
        r0, z0, r0l, z0l, r0t = s.prof(la, th, s.Bb, False); r1, z1, r1l, z1l, _ = s.prof(la, th, s.Bv, True); r = r0 + b * (r1 - r0); z = z0 + b * (z1 - z0); X = r[:, None] * er; X[:, 2] = z
        if not jac: return X
        dl = dn[:, :, 2] / rr[:, None]; dt = (n[:, None, 0] * dn[:, :, 1] - n[:, None, 1] * dn[:, :, 0]) / (rr * rr)[:, None]; rl = r0l + b * (r1l - r0l); zl = z0l + b * (z1l - z0l); rt = (1 - b) * r0t; ez = np.array([0, 0, 1.])
        J = dl[..., None] * (rl[:, None] * er + zl[:, None] * ez)[:, None] + dt[..., None] * (rt[:, None] * er + r[:, None] * et)[:, None]; return X, np.concatenate([J, ((r1 - r0)[:, None] * er + (z1 - z0)[:, None] * ez)[:, None]], 1)
    def rigid(s, X): return s.V + np.cross(s.w, X)
    def find(s, X):
        th = np.arctan2(X[:, 1], X[:, 0]); r = np.hypot(X[:, 0], X[:, 1]); z = X[:, 2]; l = s.h['l']; la = np.clip(z / s.A, -1, 1) * np.pi / 2; la = np.where(np.abs(z) > l, np.sign(z) * (l / s.A * np.pi / 2 + np.arctan2(np.abs(z) - l, r) * (1 - l / s.A)), la); r0, z0, *_ = s.prof(la, th, s.Bb, False); r1, z1, *_ = s.prof(la, th, s.Bv, True); b = np.clip(np.hypot(r - r0, z - z0) / np.hypot(r1 - r0, z1 - z0), 0, 1)
        def res(la, b): r0, z0, r0l, z0l, _ = s.prof(la, th, s.Bb, False); r1, z1, r1l, z1l, _ = s.prof(la, th, s.Bv, True); return r0 + b * (r1 - r0) - r, z0 + b * (z1 - z0) - z, r0l + b * (r1l - r0l), z0l + b * (z1l - z0l), r1 - r0, z1 - z0
        for it in range(80):
            e, g, a, c, p, q = res(la, b); D = a * q - c * p; D = np.where(np.abs(D) < 1e-12, 1e-12, D); x = (q * e - p * g) / D; y = (a * g - c * e) / D; N = np.hypot(e, g); t = np.ones_like(x)
            if N.max() < 1e-12: break
            for _ in range(12):
                A, B = np.clip(la - t * x, -np.pi / 2, np.pi / 2), np.clip(b - t * y, -.1, 1.1); k = res(A, B); bad = np.hypot(k[0], k[1]) > N * (1 - 1e-4 * t); bad &= N > 1e-12
                if not bad.any(): break
                t = np.where(bad, t / 2, t)
            la, b = A, B
        s.miss = float(N.max()); n = np.stack([np.cos(la) * np.cos(th), np.cos(la) * np.sin(th), np.sin(la)], 1); T = n / np.abs(n).max(1)[:, None]; C = np.arctan(T) * 4 / np.pi; f = np.einsum('kj,nj->nk', FM[:, 2], C).argmax(1); return f, np.einsum('nj,nj->n', FM[f, 0], C), np.einsum('nj,nj->n', FM[f, 1], C), np.clip(b, 0, 1)
    def slip(s, M): return np.zeros(M.ns, bool)


def body_volume(G): return G.vb if G.inn[0] == 'screw' else 8 * np.prod(G.inn[1]) if G.inn[0] == 'box' else 4 / 3 * np.pi * G.inn[1] ** 3


class Step2:
    """as fem.Step; the outer nodes stay in the matrix, held ones by rows of the unit matrix; the x speed on the mirror plane is held, the others are free there"""
    def __init__(s, M, G, al, fac=None):
        s.M, s.G, s.al = M, G, al; q3 = M.nq; s.X = np.empty((M.ne * q3, 3)); s.W = np.empty((M.ne, q3)); Ke = np.empty((M.ne, 27, 27)); Me = np.empty_like(Ke); Be = np.empty((3, M.ne, 8, 27)); Le = np.empty((M.ne, 8, 8)); Pe = np.empty_like(Le)
        for a in range(0, M.ne, 1000):
            c = slice(a, min(a + 1000, M.ne)); n = c.stop - a; k = slice(a * q3, c.stop * q3); X, J = G.map(*[z[k] for z in M.qp]); s.X[k] = X; J = J * np.repeat(M.hs[c], q3, 0)[..., None]; det = np.linalg.det(J); assert (det > 0).all(), 'mesh folded %g' % det.min(); Ji = np.linalg.inv(J).reshape(n, q3, 3, 3); s.W[c] = w = det.reshape(n, q3) * M.w
            g = np.einsum('eqxk,qki->eqxi', Ji, M.dphi, optimize=True); gp = np.einsum('eqxk,qki->eqxi', Ji, M.dpsi, optimize=True); W = w[..., None]; ga = g.reshape(n, -1, 27) * np.sqrt(np.repeat(w, 3, 1))[..., None]; Ke[c] = np.matmul(ga.transpose(0, 2, 1), ga); ph = M.phi[None] * np.sqrt(W); Me[c] = np.matmul(ph.transpose(0, 2, 1), ph); pw = (M.psi[None] * W).transpose(0, 2, 1)
            for x in range(3): Be[x, c] = -np.matmul(pw, g[:, :, x])
            Le[c] = np.matmul(gp.reshape(n, -1, 8).transpose(0, 2, 1), (gp * W[..., None]).reshape(n, -1, 8)); pp = M.psi[None] * np.sqrt(W); Pe[c] = np.matmul(pp.transpose(0, 2, 1), pp)
        s.Kf = M.pat(Ke); s.Mf = M.pat(Me); del Ke, Me; s.A = (s.Kf + al * s.Mf).tocsr(); s.B = [M.patb(b) for b in Be]; Lp = M.patp(Le); Mp = M.patp(Pe); s.mp = np.asarray(Mp.sum(1)).ravel(); s.vol = s.W.sum(); s.mirror = G.slip(M); two = s.mirror.any(); s.fac = {} if fac is None else fac; f = np.arange(M.ns, M.N); s.f = f; A = s.A[f][:, f].tocsr(); s.free = []
        for x in range(2 if two else 1):
            k = np.ones(len(f), bool); k[-M.ns:] = s.mirror if x else False; s.free.append(k)
            if two: d = sp.diags(k.astype(float)); H = d @ A @ d + sp.diags(np.where(k, 0., 1.)) + 0 * A            # same pattern at each step
            else: H = A[k][:, k]
            s.fac.setdefault('v%d' % x, Chol()).factor(H.tocsr())
        s.two = two; s.cut = [s.free[0], s.free[-1], s.free[-1]]; s.fac.setdefault('m', Chol()).factor(Mp)
        if al: s.fac.setdefault('l', Chol()).factor(Lp + 1e-8 * Mp)
        s.Bf = [(b[:, f] @ sp.diags(k.astype(float))).tocsr() for b, k in zip(s.B, s.cut)]; s.Bt = [b.T.tocsr() for b in s.Bf]
    def inv(s, r):
        if s.two: o = np.zeros_like(r); o[:, 0] = s.fac['v0'](r[:, 0] * s.cut[0]); o[:, 1:] = s.fac['v1'](r[:, 1:] * s.cut[1][:, None]); return o
        o = np.zeros_like(r); k = s.cut[0]; o[k] = s.fac['v0'](r[k]); return o
    def pre(s, r):
        z = s.fac['m'](r)
        if s.al: z = z + s.al * s.fac['l'](r - s.mp * (r.sum() / s.vol))
        return z - (s.mp @ z) / s.vol
    def solve(s, ub, L, p=None, tol=1e-9):
        M = s.M; f = s.f; U = np.zeros((M.N, 3)); U[:M.ns] = ub; b = (L - s.A @ U)[f]; g = -sum(s.B[x] @ U[:, x] for x in range(3)); u0 = s.inv(b)
        S = lambda q: s.inv(np.stack([s.Bt[x] @ q for x in range(3)], 1)); div = lambda v: sum(s.Bf[x] @ v[:, x] for x in range(3)); p = np.zeros(M.P) if p is None else p - (s.mp @ p) / s.vol; u = u0 - S(p); r = div(u) - g; z = s.pre(r); d = z; rz = r @ z; n = 0; rr = div(u0) - g; ref = rr @ s.pre(rr)
        while rz > tol ** 2 * ref and n < 300: q = S(d); Sd = div(q); a = rz / (d @ Sd); p = p + a * d; u = u - a * q; r = r - a * Sd; z = s.pre(r); rn = r @ z; d = z + rn / rz * d; rz = rn; n += 1
        U[f] = u; return U, p, n
    load = fem.Step.load; at = fem.Step.at; Xb = fem.Step.Xb
    def force(s, U, p, L):
        M = s.M; r = s.A @ U - L; r = r[:M.ns] + np.stack([(s.B[x].T @ p)[:M.ns] for x in range(3)], 1); return r.sum(0), np.cross(s.Xb - s.G.c, r).sum(0) + 2 * body_volume(s.G) * s.G.w


def mesh2(nt, nr, al, gap=2., fine=1.):
    """squares: the middle of each side has cells 'fine' times the even size; layers: first one at the body about half a layer thickness"""
    n = nt / 12; d = min(.15, .6 / np.sqrt(max(al, 1e-9))) / n; b0 = max(d / gap, .0015 / n); M = fem.Mesh.__new__(fem.Mesh); old = fem.grade; k = [0]
    def g(N, a0, a1, top=1.):
        k[0] += 1; return old(N, fine * 2 / nt, .999) if k[0] == 1 and fine < 1 else old(N, a0, a1, top)
    fem.grade = g
    try: M.__init__(nt, nr, 0, b0, max(3 * b0, .06 / n))
    finally: fem.grade = old
    return M


def march2(sc, nt, nr, steps=None, out=None, fine=.4, tol=1e-8):
    """force on each body, speeds in the whole room; two balls: the second is the mirror image"""
    if sc['name'][:5] in ('close', 'drift') and sc['rho'] < 100: Geo3.B, fine = 2.5, .3                                        # narrowest places, thick fluid: more squares there (chosen by the exact checks)
    two = len(sc['bodies']) == 2; xp = sc['room']['hi'][0] / 2 if two else None; rho, dt = sc['rho'], sc['dt']; al = rho / dt; M = fem.mesh(dict(body=dict(kind='box')), nt, nr, al) if sc['bodies'][0]['kind'] == 'box' else mesh2(nt, nr, al, 2. if not two else 1.5, fine); steps = steps or sc['steps']; P = probes2(sc); mir = P[:, 0] > xp if two else np.zeros(len(P), bool); PP = P.copy(); m2 = 2 if two else 1
    if two: PP[mir, 0] = 2 * xp - P[mir, 0]
    def geo(t): c, _ = poses(sc, t)[0]; V, w = rates(sc, t)[0]; return (Geo2 if OLD else Geo4 if sc['bodies'][0]['kind'] == 'box' else Geo3)(sc['bodies'][0], c, V, w, sc['room'], xp)
    pair = lambda F, k: np.stack([F, F * k])if two else F[None]
    keys = 't F T K Kold Kdiff D u iters sec'.split(); R = {k: [] for k in keys}; G = geo(0.); S = Step2(M, G, 0.); U, p, n = S.solve(G.rigid(S.Xb), np.zeros((M.N, 3)), tol=tol); F, T = S.force(U, p, np.zeros((M.N, 3))); R0 = dict(F0=pair(F, MIR), T0=pair(T, MIT), K0=m2 * rho / 2 * float((U * (S.Mf @ U)).sum())); [c.s.free_memory(everything=True) for c in S.fac.values()]; print(sc['name'], 'nodes', M.N, 'start', n, F, T, flush=True); fac = {}; p = None
    for k in range(1, steps + 1):
        t1 = time.time(); H = geo(k * dt); S = Step2(M, H, al, fac); X = S.X; uo = np.zeros_like(X); i = G.inside(X); uo[i] = G.rigid(X[i]); o = ~i; q = G.find(X[o]); uo[o] = M.field(U, *q); L = al * S.load(uo); U, p, n = S.solve(H.rigid(S.Xb), L, p, tol); F, T = S.force(U, p, L); un = S.at(U); W = S.W.ravel(); e = [m2 * rho / 2 * (W @ (v ** 2).sum(1)) for v in (un, uo, un - uo)]; D = m2 * float((U * (S.Kf @ U)).sum()); i = H.inside(PP); pr = np.full((len(P), 3), np.nan); q = H.find(PP[~i]); pr[~i] = M.field(U, *q); pr[mir] *= MIR
        for a, v in zip(keys, (k * dt, pair(F, MIR), pair(T, MIT), *e, D, pr, n, time.time() - t1)): R[a].append(v)
        w = m2 * (F @ H.V); print(k, 'F', np.round(F, 5), 'T', np.round(T, 5), 'K', round(e[0], 6), 'its', n, 'bal %.1e' % ((w - (e[0] - e[1] + e[2]) / dt - D) / max(abs(w), e[0] / dt)), 's', round(time.time() - t1, 1), flush=True); G = H
        if out and (k % 4 == 0 or k == steps): np.savez(out, **{a: np.array(v) for a, v in R.items()}, **R0, nodes=M.N, nt=nt, nr=nr)
    return R


def march_free(sc, nt, nr, out=None, steps=None, fine=.4, tol=1e-9):
    """free ball: at each step six unit motions and the old flow, then the 6 x 6 balance of the body"""
    rho, dt = sc['rho'], sc['dt']; al = rho / dt; M = mesh2(nt, nr, al, 2., fine); P = probes2(sc); c = sc['c0'].copy(); Uo = np.zeros(6); ms = sc['mass']; fac = {}; G = None; Uf = None; Z = np.zeros((M.N, 3)); guess = [None] * 7; W = np.r_[sc['W'], 0, 0, 0]; keys = 't F T U c K Kold Kdiff D u iters sec'.split(); R = {k: [] for k in keys}
    for k in range(1, (steps or sc['steps']) + 1):
        t1 = time.time(); c = c + dt * Uo[:3]; H = Geo3(BALL, c, (0, 0, 0), (0, 0, 0), sc['room']); S = Step2(M, H, al, fac); uo = np.zeros_like(S.X)
        if G is not None: i = G.inside(S.X); uo[i] = G.rigid(S.X[i]); o = ~i; uo[o] = M.field(Uf, *G.find(S.X[o]))
        L = al * S.load(uo); A = np.zeros((6, 6)); sol = []; its = 0
        for j in range(7):                                                                                # 6: old flow with the body held
            e = np.eye(7)[j]; H.V, H.w = e[:3], e[3:6]; q, guess[j], n = S.solve(H.rigid(S.Xb), L if j == 6 else Z, guess[j], tol); f = np.r_[S.force(q, guess[j], L if j == 6 else Z)]; sol.append(q); its += n
            if j < 6: A[:, j] = f
            else: b = f
        U = np.linalg.solve(A + np.diag(ms / dt), W + ms * Uo / dt - b); Uf = sum(u * q for u, q in zip(U, sol)) + sol[6]; f = A @ U + b; H.V, H.w = U[:3], U[3:]; un = S.at(Uf); w = S.W.ravel(); e = [rho / 2 * (w @ (v ** 2).sum(1)) for v in (un, uo, un - uo)]; D = float((Uf * (S.Kf @ Uf)).sum()) + 2 * body_volume(H) * U[3:] @ U[3:]; i = H.inside(P); pr = np.full((len(P), 3), np.nan); pr[~i] = M.field(Uf, *H.find(P[~i]))
        for a, v in zip(keys, (k * dt, f[None, :3], f[None, 3:], U, c.copy(), *e, D, pr, its, time.time() - t1)): R[a].append(v)
        print(k, 'gap %.5f' % (c[2] - 1), 'U', np.round(U, 5), 'F', np.round(f[:3], 3), 'sym %.0e' % (np.abs(A - A.T).max() / A.max()), 'bal %.1e' % ((f @ U - (e[0] - e[1] + e[2]) / dt - D) / max(abs(f @ U), e[0] / dt)), its, round(time.time() - t1, 1), flush=True); G = H; Uo = U
        if out: np.savez(out, **{a: np.array(v) for a, v in R.items()}, nodes=M.N, nt=nt, nr=nr)


def exact(nt, nr, fine=.4):
    """the mirrored balls of exact/two_balls.json: line of centres = x here (their z), plane x = 0"""
    d = json.load(open('two_balls.json')); room = dict(kind='ball', cen=(0, 0, 0), rad=4.); fac = {}
    for e in d:
        E = np.array(e['M']); c = 1 + e['gap'] / 2; M = mesh2(nt, nr, e['al'], 1.5, fine); G = (Geo2 if OLD else Geo3)(BALL, (-c, 0, 0), (0, 0, 0), (0, 0, 0), room, 0.); S = Step2(M, G, float(e['al']), fac); w = 0; o = []; dd = np.sqrt(np.diag(E))
        # their ball 0 sits at z = -c, z -> x, x -> y, y -> z
        for name, j, V, om, sg in (('toward', 2, (1, 0, 0), (0, 0, 0), -1), ('together', 0, (0, 1, 0), (0, 0, 0), 1), ('spin line', 5, (0, 0, 0), (1, 0, 0), 1), ('spin across', 4, (0, 0, 0), (0, 0, 1), -1)):
            G.V, G.w = np.array(V, float), np.array(om, float); U, p, n = S.solve(G.rigid(S.Xb), np.zeros((M.N, 3)), tol=1e-9); F, T = S.force(U, p, np.zeros((M.N, 3))); got = np.r_[F[1], F[2], F[0], T[1], T[2], T[0]]; true = E[:6, j] + sg * E[:6, 6 + j]; er = np.abs(got - true) / (dd[:6] * dd[j]); w = max(w, er.max()); o.append('%s %.4g/%.4g %.2f%%' % (name, got[j], true[j], 100 * er.max()))
        print('gap', e['gap'], 'al', e['al'], 'its', n, '| worst %.3f%% |' % (100 * w), '; '.join(o), flush=True)


def flux(M, U, G, z=None):
    """flow through the disc r < r0 + a (the fin's reach) at height z = minus the flow through the ring outside it; z None: mean over one pitch in the middle, |z| < 1.5"""
    a = G.h['r0'] + G.h['a']; R = G.h['R']; H = G.h['pitch'] / 2; Z = (np.arange(24) + .5) / 24 * 2 * H - H if z is None else [z]; x, w = np.polynomial.legendre.leggauss(8); r = a + (R - a) * (x + 1) / 2; w = w * (R - a) / 2 * r; m = 120; th = 2 * np.pi * np.arange(m) / m
    key = (z, m)
    if not hasattr(G, 'fx'): G.fx = {}
    if key not in G.fx: A, B, C = [q.ravel() for q in np.meshgrid(r, th, Z, indexing='ij')]; G.fx[key] = G.find(np.stack([A * np.cos(B), A * np.sin(B), C], 1))
    u = M.field(U, *G.fx[key])[:, 2].reshape(len(r), -1); return -float(w @ u.sum(1) * 2 * np.pi / m / len(Z))


def screw_rest(nt, nr, p, turn, out=None):
    t0 = time.time(); G = Screw(screw(p), np.radians(turn)); M = mesh2(nt, nr, 0.); S = Step2(M, G, 0.); R = np.zeros((6, 6)); q = []; print('nodes', M.N, 'fluid', S.vol, 'should be', np.pi * 4 * 6 + 4 / 3 * np.pi * 8 - G.vb, 'factor GB', S.fac['v0'].gb(), round(time.time() - t0), flush=True)
    for j in range(6): e = np.eye(6)[j]; G.V, G.w = e[:3], e[3:]; U, pr, n = S.solve(G.rigid(S.Xb), np.zeros((M.N, 3)), tol=1e-9); F, T = S.force(U, pr, np.zeros((M.N, 3))); R[:, j] = np.r_[F, T]; q.append([flux(M, U, G, z) for z in (None, 0., .5)]); print(j, n, np.round(R[:, j], 4), 'flow (mean over a pitch, at 0, at .5)', np.round(q[-1], 5), 'find %.0e' % G.miss, round(time.time() - t0), flush=True)
    if out: np.savez(out, R=R, flow=np.array(q), nodes=M.N, turn=turn, p=p, vb=G.vb)
    d = np.sqrt(np.diag(R)); print('sym %.1e' % (np.abs(R - R.T) / np.outer(d, d)).max(), 'torque %.5g thrust %.5g flow %.5g' % (R[5, 5], R[2, 5], q[5][0]))


def screw_march(name, nt, nr, out=None, steps=None, tol=1e-8):
    """the screw turning at rate 1 from the resting slow flow; name = screwrun-density-step. Solved in the screw's own axes, where nothing in the matrices changes; the old speed is read at the same point of the room. Results in the room's axes (tube axis z), screw's angle = t"""
    _, r, d = name.split('-'); rho, dt = RHO[r], DT[d]; steps = steps or (16 if d == 'a' else 32); al = rho / dt; h = screw(4); G = Screw(h, 0.); M = mesh2(nt, nr, al, 1.); S = Step2(M, G, 0.); Z = np.zeros((M.N, 3)); U, p, n = S.solve(G.rigid(S.Xb), Z, tol=tol); F, T = S.force(U, p, Z); wd = 2 * G.vb
    keys = 't F T K Kold Kdiff D flow iters sec'.split(); R = {k: [] for k in keys}; R0 = dict(F0=F, T0=T, K0=rho / 2 * float((U * (S.Mf @ U)).sum()), flow0=flux(M, U, G)); print(name, 'nodes', M.N, 'start', n, F, T, R0['flow0'], flush=True); [c.s.free_memory(everything=True) for c in S.fac.values()]
    S = Step2(M, G, al); q = rot((0, 0, 1), dt); Y = S.X @ q.T; i = level(h, Y) < 0; o = ~i; w = G.find(Y[o]); W = S.W.ravel(); p = None; print('points read, miss %.0e' % G.miss, 'swept', W[i].sum(), flush=True)
    for k in range(1, steps + 1):
        t1 = time.time(); uo = np.empty_like(Y); uo[i] = G.rigid(Y[i]); uo[o] = M.field(U, *w); uo = uo @ q; L = al * S.load(uo); U, p, n = S.solve(G.rigid(S.Xb), L, p, tol); F, T = S.force(U, p, L); un = S.at(U); e = [rho / 2 * (W @ (v ** 2).sum(1)) for v in (un, uo, un - uo)]; D = float((U * (S.Kf @ U)).sum()) + wd; Qk = rot((0, 0, 1), k * dt)
        for a, v in zip(keys, (k * dt, Qk @ F, Qk @ T, *e, D, flux(M, U, G), n, time.time() - t1)): R[a].append(v)
        print(k, 'F', np.round(Qk @ F, 4), 'T', np.round(Qk @ T, 4), 'flow', round(R['flow'][-1], 5), 'K', round(e[0], 5), n, 'bal %.1e' % ((T[2] - (e[0] - e[1] + e[2]) / dt - D) / max(abs(T[2]), e[0] / dt)), round(time.time() - t1, 1), flush=True)
    if out: np.savez(out, **{a: np.array(v) for a, v in R.items()}, **R0, nodes=M.N, nt=nt, nr=nr)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'exact': Geo3.B = float(a.pop(5)) if len(a) > 5 else Geo3.B; exact(int(a[2]), int(a[3]), *map(float, a[4:]))
    elif a[1].startswith('screwrun'): screw_march(a[1], int(a[2]), int(a[3]), a[4] if len(a) > 4 else None, int(a[5]) if len(a) > 5 else None)
    elif a[1].startswith('drop'): march_free(drop(a[1]), int(a[2]), int(a[3]), a[4] if len(a) > 4 else None, int(a[5]) if len(a) > 5 else None)
    elif a[1] == 'screw': screw_rest(int(a[2]), int(a[3]), int(a[4]), float(a[5]), a[6] if len(a) > 6 else None)
    else: march2(scene2(a[1]), int(a[2]), int(a[3]), int(a[5]) if len(a) > 5 else None, a[4] if len(a) > 4 else None)
    try: import resource; print('peak GB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    except Exception: pass
