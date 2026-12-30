"""One soft sheet in a closed water room, one implicit step. The body's functions stop at its face; the water reads them at an averaged place.
Speed = curl A, A has three parts in the room's axes, each made of the same scalar functions:
 in the body    S = cubic splines on the rest grid + ten quadratics of the room place (one set for the whole body, or times degree-2 splines: loc)
 in the water   H S(place read) + room splines x {U = 1 - H; missed place (3); share^3 (d - L(1 - e^{-d/L})) cut(d) for two or more L}
 place = foot + (x - foot)/(1 + 2 s), foot = average over the body's surface with weight 1/r^PW; d = (integral of 1/r^PW, scaled)^(-1/(PW-2)); H = (1-s)^2 (1+2s); s^4 = 1 - (1-(d/w)^4) prod over walls (1-(d/(d+e))^4)
Surface sums: panels halved until small against their distance, 6 x 6 Gauss points each, on the true curved surface. Equations dense."""
import sys, os, json, time, resource, math, numpy as np, numba as nb, scipy.linalg as la, scipy.linalg.blas as bl
import rcscene as sc, meshes
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]]); PAIR = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
opt = dict(cache=True, fastmath=False, nogil=True)
def mul(a, b):
    o = np.empty(np.broadcast(a, b).shape); o[0] = a[0] * b[0]; o[1:4] = a[1:4] * b[0] + a[0] * b[1:4]
    for i, j in PAIR: n = HI[i, j]; o[n] = a[n] * b[0] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i] + a[0] * b[n]
    return o
def comp(a, f, g, h):
    o = np.empty_like(a); o[0] = f; o[1:4] = g * a[1:4]
    for i, j in PAIR: n = HI[i, j]; o[n] = h * a[1 + i] * a[1 + j] + g * a[n]
    return o
def one(n, v=1.): j = np.zeros((10, n)); j[0] = v; return j
def cutj(d, D): e = d[0]; q = np.clip(1 - (e / D)**2, 0, None); return comp(d, q**3, -6 * e / D**2 * q * q, -6 / D**2 * q * q + 24 * e * e / D**4 * q)
GX, GW = np.polynomial.legendre.leggauss(6)


@nb.njit(parallel=True, **opt)
def averages(x, h, Rad, c, Qm, pat, pw, eta):
    """x (n, 3); body box half sizes h, bend radius Rad (0: flat, axes Qm); pat (m, 6): axis of the face, its sign, ranges of the two others.
    -> W (n, 10) and sums N (n, 18, 10) of y - x, X, X + F (x - y), F with weight 1/r^pw and the weight's slopes; number of panels"""
    n = len(x); W = np.zeros((n, 10)); N = np.zeros((n, 18, 10)); cnt = np.zeros(n, np.int64); ng = len(GX)
    for i in nb.prange(n):
        st = np.empty((4000, 5)); m = 0; f = np.zeros(18); K = np.zeros(10); q = np.zeros(3); px, py, pz = x[i]
        for k in range(len(pat)): st[m, 0] = pat[k, 0] * pat[k, 1] + (.5 * pat[k, 1]); st[m, 1:] = pat[k, 2:]; m += 1
        while m:
            m -= 1; z = st[m, 0]; sg = 1. if z > 0 else -1.; a = int(abs(z)); u0, u1, v0, v1 = st[m, 1], st[m, 2], st[m, 3], st[m, 4]; b = (a + 1) % 3; e = (a + 2) % 3; q[a] = sg * h[a]; q[b] = .5 * (u0 + u1); q[e] = .5 * (v0 + v1)
            if Rad > 0: r = Rad - q[2]; t = q[0] / Rad; y0, y1, y2 = c[0] + r * math.sin(t), c[1] + q[1], c[2] + Rad - r * math.cos(t)
            else: y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]
            hu, hv = .5 * (u1 - u0), .5 * (v1 - v0); D = math.sqrt((px - y0)**2 + (py - y1)**2 + (pz - y2)**2); hm = max(hu, hv)
            if hm > eta * D and m < 3990 and hm > 1e-7:
                if hu > 2 * hv: w = q[b]; st[m] = np.array([z, u0, w, v0, v1]); st[m + 1] = np.array([z, w, u1, v0, v1]); m += 2
                elif hv > 2 * hu: w = q[e]; st[m] = np.array([z, u0, u1, v0, w]); st[m + 1] = np.array([z, u0, u1, w, v1]); m += 2
                else: w, s = q[b], q[e]; st[m] = np.array([z, u0, w, v0, s]); st[m + 1] = np.array([z, w, u1, v0, s]); st[m + 2] = np.array([z, u0, w, s, v1]); st[m + 3] = np.array([z, w, u1, s, v1]); m += 4
                continue
            cnt[i] += 1; ub, vb = q[b], q[e]
            for ia in range(ng):
                q[b] = ub + hu * GX[ia]
                for ib in range(ng):
                    q[e] = vb + hv * GX[ib]; w = GW[ia] * GW[ib] * hu * hv
                    if Rad > 0:
                        r = Rad - q[2]; t = q[0] / Rad; S, C = math.sin(t), math.cos(t); y0, y1, y2 = c[0] + r * S, c[1] + q[1], c[2] + Rad - r * C; g = Rad / r
                        if a != 0: w /= g
                        F = (g * C, 0., g * S, 0., 1., 0., -S, 0., C)
                    else:
                        y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]; F = (Qm[0, 0], Qm[1, 0], Qm[2, 0], Qm[0, 1], Qm[1, 1], Qm[2, 1], Qm[0, 2], Qm[1, 2], Qm[2, 2])
                    d0, d1, d2 = px - y0, py - y1, pz - y2; r2 = d0 * d0 + d1 * d1 + d2 * d2; k0 = w * r2**(-.5 * pw); k1 = -pw * k0 / r2; k2 = -(pw + 2) * k1 / r2
                    K[0] = k0; K[1] = k1 * d0; K[2] = k1 * d1; K[3] = k1 * d2; K[4] = k1 + k2 * d0 * d0; K[5] = k1 + k2 * d1 * d1; K[6] = k1 + k2 * d2 * d2; K[7] = k2 * d0 * d1; K[8] = k2 * d0 * d2; K[9] = k2 * d1 * d2
                    f[0], f[1], f[2] = -d0, -d1, -d2
                    for j in range(3): f[3 + j] = q[j]; f[6 + j] = q[j] + F[3 * j] * d0 + F[3 * j + 1] * d1 + F[3 * j + 2] * d2
                    for j in range(9): f[9 + j] = F[j]
                    for l in range(10): W[i, l] += K[l]
                    for j in range(18):
                        fj = f[j]
                        for l in range(10): N[i, j, l] += fj * K[l]
    return W, N, cnt


@nb.njit(**opt)
def spl(t, m, p, x, o):                            # p + 1 live splines with two slopes; first index
    n = m - p - 1; i = p
    while i < n - 1 and x >= t[i + 1]: i += 1
    N = np.zeros((4, 5)); N[0, 1] = 1.
    for q in range(1, p + 1):
        for r in range(q + 1):
            a = i - q + r; v = 0.; d = t[a + q] - t[a]
            if r > 0 and d > 0: v += (x - t[a]) / d * N[q - 1, r]
            d = t[a + q + 1] - t[a + 1]
            if r < q and d > 0: v += (t[a + q + 1] - x) / d * N[q - 1, r + 1]
            N[q, 1 + r] = v
    for r in range(p + 1):
        o[0, r] = N[p, 1 + r]; a = i - p + r; d1 = t[a + p] - t[a]; d2 = t[a + p + 1] - t[a + 1]; c1 = p / d1 if r > 0 and d1 > 0 else 0.; c2 = p / d2 if r < p and d2 > 0 else 0.
        o[1, r] = (c1 * N[p - 1, r] if r > 0 else 0.) - (c2 * N[p - 1, r + 1] if r < p else 0.); s = 0.
        for w, b, c in ((0, a, c1), (1, a + 1, -c2)):
            if c == 0.: continue
            rr = r - 1 + w; e1 = t[b + p - 1] - t[b]; e2 = t[b + p] - t[b + 1]
            if rr > 0 and e1 > 0: s += c * (p - 1) / e1 * N[p - 2, rr]
            if rr < p - 1 and e2 > 0: s -= c * (p - 1) / e2 * N[p - 2, rr + 1]
        o[2, r] = s
    return i - p
@nb.njit(**opt)
def jm(a, b, o):
    o[0] = a[0] * b[0]
    for i in range(1, 4): o[i] = a[i] * b[0] + a[0] * b[i]
    o[4] = a[4] * b[0] + 2 * a[1] * b[1] + a[0] * b[4]; o[5] = a[5] * b[0] + 2 * a[2] * b[2] + a[0] * b[5]; o[6] = a[6] * b[0] + 2 * a[3] * b[3] + a[0] * b[6]
    o[7] = a[7] * b[0] + a[1] * b[2] + a[2] * b[1] + a[0] * b[7]; o[8] = a[8] * b[0] + a[1] * b[3] + a[3] * b[1] + a[0] * b[8]; o[9] = a[9] * b[0] + a[2] * b[3] + a[3] * b[2] + a[0] * b[9]
@nb.njit(**opt)
def push(T, X, Y, Z, o):                           # T: jet in rest place -> room; X, Y, Z jets of the rest place
    o[0] = T[0]
    for i in range(3): o[1 + i] = T[1] * X[1 + i] + T[2] * Y[1 + i] + T[3] * Z[1 + i]
    for n, i, j in ((4, 1, 1), (5, 2, 2), (6, 3, 3), (7, 1, 2), (8, 1, 3), (9, 2, 3)):
        o[n] = T[4] * X[i] * X[j] + T[5] * Y[i] * Y[j] + T[6] * Z[i] * Z[j] + T[7] * (X[i] * Y[j] + X[j] * Y[i]) + T[8] * (X[i] * Z[j] + X[j] * Z[i]) + T[9] * (Y[i] * Z[j] + Y[j] * Z[i]) + T[1] * X[n] + T[2] * Y[n] + T[3] * Z[n]
@nb.njit(**opt)
def tens(v, a, b, c, o):
    x0, x1, x2, y0, y1, y2, z0, z1, z2 = v[0, 0, a], v[0, 1, a], v[0, 2, a], v[1, 0, b], v[1, 1, b], v[1, 2, b], v[2, 0, c], v[2, 1, c], v[2, 2, c]
    o[0] = x0 * y0 * z0; o[1] = x1 * y0 * z0; o[2] = x0 * y1 * z0; o[3] = x0 * y0 * z1; o[4] = x2 * y0 * z0; o[5] = x0 * y2 * z0; o[6] = x0 * y0 * z2; o[7] = x1 * y1 * z0; o[8] = x1 * y0 * z1; o[9] = x0 * y1 * z1


@nb.njit(**opt)
def fill(x, fac, H, X, Q, kr, nr, kb, nbk, kl, nl, off, mark, cols, G):
    """live scalar functions of one piece. fac (nf, q, 10) room factors, for each part of the surface: H (q, 10), X (3, q, 10) rest place, Q (10, q, 10) quadratics; off: first columns: room factors..., body splines, quadratics.
    G (9, q, f): slopes and second slopes; mark: work array of the size of all scalar functions, -1; returns the count"""
    nq = len(x); nf = len(fac); f = 0; v = np.zeros((3, 3, 4)); s = np.zeros(3, np.int64); T = np.zeros(10); o = np.zeros(10); p = np.zeros(10); my, mz = nr[1] - 4, nr[2] - 4; G[:] = 0
    def_ = 0
    for q in range(nq):
        any_ = False
        for k in range(nf):
            if fac[k, q, 0] != 0 or fac[k, q, 4] != 0 or fac[k, q, 5] != 0 or fac[k, q, 6] != 0: any_ = True
        if any_:
            for d in range(3): s[d] = spl(kr[d], nr[d], 3, x[q, d], v[d])
            for a in range(4):
                for b in range(4):
                    for c in range(4):
                        g = ((s[0] + a) * my + s[1] + b) * mz + s[2] + c; tens(v, a, b, c, T)
                        for k in range(nf):
                            h = fac[k, q]
                            if h[0] == 0 and h[4] == 0 and h[5] == 0 and h[6] == 0: continue
                            i = off[k] + g; j = mark[i]
                            if j == -2: continue
                            if j < 0: j = f; mark[i] = f; cols[f] = i; f += 1
                            jm(h, T, o)
                            for l in range(9): G[l, q, j] = o[1 + l]
        for u in range(len(H)):
          h = H[u, q]
          if h[0] == 0 and h[4] == 0 and h[5] == 0 and h[6] == 0: continue
          X_, Y_, Z_ = X[u, 0, q], X[u, 1, q], X[u, 2, q]; inside = h[0] == 1. and h[4] == 0 and h[1] == 0 and h[2] == 0
          for d in range(3): s[d] = spl(kb[d], nbk[d], 3, min(max(X[u, d, q, 0], kb[d, 0] + 1e-9), kb[d, nbk[d] - 1] - 1e-9), v[d])
          for a in range(4):
              for b in range(4):
                  for c in range(4):
                      i = off[nf] + ((s[0] + a) * (nbk[1] - 4) + s[1] + b) * (nbk[2] - 4) + s[2] + c; j = mark[i]
                      if j == -2: continue
                      if j < 0: j = f; mark[i] = f; cols[f] = i; f += 1
                      tens(v, a, b, c, T); push(T, X_, Y_, Z_, p)
                      if not inside: jm(h, p, o); p[:] = o
                      for l in range(9): G[l, q, j] += p[1 + l]
          if nl[0] == 0:
              for m in range(10):
                  i = off[nf + 1] + m; j = mark[i]
                  if j == -2: continue
                  if j < 0: j = f; mark[i] = f; cols[f] = i; f += 1
                  jm(h, Q[u, m, q], o)
                  for l in range(9): G[l, q, j] += o[1 + l]
          else:
              for d in range(3): s[d] = spl(kl[d], nl[d], 2, min(max(X[u, d, q, 0], kl[d, 0] + 1e-9), kl[d, nl[d] - 1] - 1e-9), v[d])
              for a in range(3):
                  for b in range(3):
                      for c in range(3):
                          g = ((s[0] + a) * (nl[1] - 3) + s[1] + b) * (nl[2] - 3) + s[2] + c; tens(v, a, b, c, T); push(T, X_, Y_, Z_, p)
                          if not inside: jm(h, p, o); p[:] = o
                          for m in range(10):
                              i = off[nf + 1] + 10 * g + m; j = mark[i]
                              if j == -2: continue
                              if j < 0: j = f; mark[i] = f; cols[f] = i; f += 1
                              jm(p, Q[u, m, q], o)
                              for l in range(9): G[l, q, j] += o[1 + l]
    for k in range(f): mark[cols[k]] = -1
    return f
@nb.njit(parallel=True, cache=True)
def put(K, I, k):                                  # K[I, I] += k, by rows
    for a in nb.prange(len(I)):
        r = K[I[a]]; s = k[a]
        for b in range(len(I)): r[I[b]] += s[b]


def lines(a, b, h): return np.linspace(a, b, max(1, int(round((b - a) / h))) + 1)
def knots(g, p): return np.r_[[g[0]] * p, g, [g[-1]] * p]
def pad(ks): n = np.array([len(k) for k in ks]); o = np.zeros((3, n.max())); [o.__setitem__((d, slice(0, n[d])), ks[d]) for d in range(3)]; return o, n


class Form:
    def __init__(s, scene, h=1., hb=.5, w=1., loc=0., Ls=(.5, .1), D=2., pw=4., fine=1, wall=1, phi=1, reach=.5, eta=.7, free=1, thin=0, part=2.):
        s.sc, s.h, s.w, s.D, s.pw, s.wall, s.phi, s.eta, s.free = scene, h, w, D * h, float(pw), wall, phi, eta, free; b = s.b = scene['bodies'][0]; s.al = scene['al']; s.mu = float(b['ratio']); s.room = np.array(scene['room']); s.hf = np.array(b['half']); s.Rad = float(b.get('Rad', 0.)); s.c = np.array(b['c']); s.Q = np.array(b.get('Q', np.eye(3))); s.Ls = [l * h for l in Ls]
        while s.al and s.Ls[-1] > 1.5 * s.al**-.5: s.Ls.append(s.Ls[-1] / 5)
        s.kr = [knots(lines(0, L, h), 3) for L in s.room]; cuts = [set(), set(), set()]
        for l in scene['loads'].values():
            for p in l:
                for d in range(3): cuts[d] |= {round(float(v), 9) for v in (p['box'][0][d], p['box'][1][d]) if abs(abs(v) - s.hf[d]) > 1e-9}
        g = []                                     # rest grid: even lines, reach beyond the faces; near a load's edge (and, thin, near the faces) lines by thirds, as in the older code: a load that starts at a line is a datum of the scene
        for d in range(3):
            e = lines(-s.hf[d] - reach * h, s.hf[d] + reach * h, hb); near = [.15 * h]
            while near[-1] > min(s.hf) + 1e-12: near.append(near[-1] / 3)
            if fine and cuts[d]: e = np.r_[[v for v in e if min(abs(v - c) for c in cuts[d]) > .1 * h], [c + q * t for c in cuts[d] for t in [0.] + near for q in (-1, 1)]]
            if thin: v = s.hf[d]; e = np.r_[[x for x in e if abs(abs(x) - v) > .1 * h], [q * (v - t) for t in [0.] + near if t < v for q in (-1, 1)]]
            e = np.unique(np.round(e, 9)); g.append(e)
        s.g = g; s.kb = [knots(e, 3) for e in g]; s.kl = [knots(lines(-s.hf[d] - reach * h, s.hf[d] + reach * h, loc), 2) for d in range(3)] if loc else None
        s.nR = int(np.prod([len(k) - 4 for k in s.kr])); s.npt = max(1, int(np.ceil(2 * s.hf[0] / (part * h) - .25))) if part else 1; s.nf = 1 + 3 * phi + len(s.Ls) * s.npt; s.nB = int(np.prod([len(k) - 4 for k in s.kb])); s.nQ = 10 * (int(np.prod([len(k) - 3 for k in s.kl])) if loc else 1); s.off = np.r_[np.arange(s.nf + 1) * s.nR, s.nf * s.nR + s.nB]; s.Ns = int(s.off[-1] + s.nQ)
        n = [len(k) - 4 for k in s.kr]; z = np.ones(n, bool); z[2:-2, 2:-2, 2:-2] = False; s.dead = np.zeros(s.Ns, bool)
        for k in range(s.nf): s.dead[k * s.nR:(k + 1) * s.nR] = z.ravel() & (k == 0 or not free or (k <= 3 * phi and not wall))
        tw = np.arange(s.Ns); sg = np.ones(s.Ns)   # partner of a function in the mirror y -> room - y, and its sign
        i = np.arange(s.nR).reshape(n)[:, ::-1].ravel()
        for k in range(s.nf): tw[s.off[k]:s.off[k] + s.nR] = s.off[k] + i; sg[s.off[k]:s.off[k] + s.nR] = -1 if phi and k == 2 else 1
        n = [len(k) - 4 for k in s.kb]; tw[s.off[s.nf]:s.off[s.nf] + s.nB] = s.off[s.nf] + np.arange(s.nB).reshape(n)[:, ::-1].ravel(); s.dead0 = s.dead; s.odd = np.array([1, 1, -1, 1, 1, 1, 1, -1, 1, -1.])      # 1 x y z xx yy zz xy xz yz
        if loc: n = [len(k) - 3 for k in s.kl]; i = np.arange(s.nQ // 10).reshape(n)[:, ::-1].ravel(); tw[s.off[-1]:] = s.off[-1] + (i[:, None] * 10 + np.arange(10)).ravel(); sg[s.off[-1]:] = np.tile(s.odd, s.nQ // 10)
        else: sg[s.off[-1]:] = s.odd
        s.tw, s.sg = tw, sg; pat = []; m = [max(1, int(np.ceil(v / .5))) for v in s.hf]
        for a in range(3):
            b_, e_ = (a + 1) % 3, (a + 2) % 3; U, V = np.linspace(-s.hf[b_], s.hf[b_], 2 * m[b_] + 1), np.linspace(-s.hf[e_], s.hf[e_], 2 * m[e_] + 1) if s.hf[e_] > .3 else np.array([-s.hf[e_], s.hf[e_]]); U = U if s.hf[b_] > .3 else np.array([-s.hf[b_], s.hf[b_]])
            for q in (-1, 1): pat += [[a, q, U[i], U[i + 1], V[j], V[j + 1]] for i in range(len(U) - 1) for j in range(len(V) - 1)]
        pat = np.array(pat, float); s.pats = []; cut = np.linspace(-s.hf[0], s.hf[0], s.npt + 1)      # parts: even pieces along the first rest axis
        for k in range(s.npt):
            o = []
            for a, q, u0, u1, v0, v1 in pat:
                if a == 0:
                    if (q < 0 and k == 0) or (q > 0 and k == s.npt - 1): o.append([a, q, u0, u1, v0, v1])
                elif a == 1: v0, v1 = max(v0, cut[k]), min(v1, cut[k + 1]); o += [[a, q, u0, u1, v0, v1]] * int(v1 > v0 + 1e-9)
                else: u0, u1 = max(u0, cut[k]), min(u1, cut[k + 1]); o += [[a, q, u0, u1, v0, v1]] * int(u1 > u0 + 1e-9)
            s.pats.append(np.array(o, float))
        s.pan = 0; s.tav = 0.; s.scale = 2 * np.pi / (s.pw - 2)
    def inv(s, x):                                 # rest place with slopes, true body map
        n = len(x); y = (x - s.c) @ s.Q; J = []
        for k in range(3): j = np.zeros((10, n)); j[0] = y[:, k]; j[1:4] = s.Q[:, k][:, None]; J.append(j)
        if s.Rad:
            u, z = J[0], one(n, s.Rad) - J[2]; r2 = mul(u, u) + mul(z, z); r = comp(r2, r2[0]**.5, .5 * r2[0]**-.5, -.25 * r2[0]**-1.5); a, b = u[0], z[0]; q = r2[0]; o = np.zeros((10, n)); o[0] = np.arctan2(a, b); fa, fb = b / q, -a / q; faa, fab = -2 * a * b / q**2, (a * a - b * b) / q**2
            for i in range(3): o[1 + i] = fa * u[1 + i] + fb * z[1 + i]
            for i, j in PAIR: o[HI[i, j]] = faa * u[1 + i] * u[1 + j] + fab * (u[1 + i] * z[1 + j] + u[1 + j] * z[1 + i]) - faa * z[1 + i] * z[1 + j] + fa * u[HI[i, j]] + fb * z[HI[i, j]]
            J = [s.Rad * o, J[1], one(n, s.Rad) - r]
        return J
    def quad(s, p):                                # ten quadratics of a place given by jets
        u, v, w = [q.copy() for q in p]; m = s.room / 2; m = np.array([s.c[0], s.room[1] / 2, s.c[2] + .5 * min(s.Rad, 2.)]); u[0] -= m[0]; v[0] -= m[1]; w[0] -= m[2]; return np.stack([one(u.shape[1]), u, v, w, mul(u, u), mul(v, v), mul(w, w), mul(u, v), mul(u, w), mul(v, w)])
    def read(s, x, k=0):
        """d, foot, averaged rest place, straight continuation: jets"""
        t = time.time(); W, N, c = averages(x, s.hf, s.Rad, s.c, s.Q, s.pats[k], s.pw, s.eta); s.tav += time.time() - t; s.pan += int(c.sum()); W = W.T; iw = comp(W, 1 / W[0], -1 / W[0]**2, 2 / W[0]**3); A = [mul(N[:, j].T, iw) for j in range(18)]; e = -1 / (s.pw - 2); v = W[0] / s.scale; d = comp(W, v**e, e * v**(e - 1) / s.scale, e * (e - 1) * v**(e - 2) / s.scale**2); foot = A[:3]
        for k in range(3): foot[k][0] += x[:, k]
        C = []
        for k in range(3):
            g = A[6 + k].copy(); F = A[9 + 3 * k:12 + 3 * k]
            for i in range(3): g[1 + i] += F[i][0]
            for i, j in PAIR: g[HI[i, j]] += F[i][1 + j] + F[j][1 + i]
            C.append(g)
        return d, foot, A[3:6], C
    def gap(s, d, others, w):
        a = np.maximum(d[0], 1e-300); S = one(d.shape[1], w**-4.); d4 = comp(d, a**4, 4 * a**3, 12 * a**2)
        for e in others: q = d + e; v = q[0]; q = comp(q, v**-4, -4 * v**-5, 20 * v**-6); S = S + q - mul(d4, mul(S, q))
        v = S[0]; r = mul(d, comp(S, v**.25, .25 * v**-.75, -.1875 * v**-1.75)); on = r[0] < 1; e = np.minimum(r[0], 1); b = 1 + 2 * e
        return on, comp(r, (1 - e)**2 * b, -6 * e * (1 - e) * on, (12 * e - 6) * on), comp(r, 1 / b, -2 / b**2, 8 / b**3), comp(r, 2 * e / b, 2 / b**2, -8 / b**3)
    def water(s, x):
        """factors of the room splines (nf, n, 10), H (n, 10), rest place read (3, n, 10), quadratics (10, n, 10)"""
        n = len(x); rd = [s.read(x, k) for k in range(s.npt)]; ds = [q[0] for q in rd]; W = []; xj = []; HH, XX, QQ = [], [], []; U = one(n); V = [np.zeros((10, n)) for _ in range(3)]
        for k in range(3):
            j = np.zeros((10, n)); j[0] = x[:, k]; j[1 + k] = 1; xj.append(j); W += [j, one(n, s.room[k]) - j]
        for k, (d, foot, RX, C) in enumerate(rd):
            on, H, g, _ = s.gap(d, ds[:k] + ds[k + 1:] + W, s.w); H = H * on; U = U - H; p = [f + mul(a - f, g) for a, f in zip(xj, foot)]; X = [a + mul(c - a, g) for a, c in zip(RX, C)]; V = [v + mul(H, a - q) for v, a, q in zip(V, xj, p)]; HH.append(H.T); XX.append(np.array(X).transpose(0, 2, 1)); QQ.append(s.quad(p).transpose(0, 2, 1))
        F = [U]
        if s.phi:
            if s.wall:
                f = one(n)
                for d in ds: f = mul(f, one(n) - cutj(d, 1.5 * s.w))
                f = one(n) - f
                for c in range(6): o, Hw, _, gw = s.gap(W[c], ds + W[:c] + W[c + 1:], s.w); V[c // 2] = V[c // 2] + mul(f, mul(Hw * o, mul(W[c] * (1. if c % 2 == 0 else -1.), gw)))
            F += V
        inv = lambda e: comp(e, 1 / e[0], -1 / e[0]**2, 2 / e[0]**3); T = sum(inv(e) for e in ds + W)
        for d in ds:
            z = mul(inv(d), inv(T)); z = mul(mul(z, mul(z, z)), cutj(d, s.D))
            for L in s.Ls: y = d[0] / L; e = np.exp(-y); F.append(mul(z, comp(d, d[0] + L * np.expm1(-y), -np.expm1(-y), e / L)))
        F = np.array(F).transpose(0, 2, 1); F[np.abs(F) < 1e-15] = 0; return F, np.array(HH), np.array(XX), np.array(QQ)
    def point(s, x, lab):
        if lab == 0: return s.water(x)
        n = len(x); X = s.inv(x); H = one(n).T.copy()[None]; xj = []
        for k in range(3): j = np.zeros((10, n)); j[0] = x[:, k]; j[1 + k] = 1; xj.append(j)
        return np.zeros((s.nf, n, 10)), H, np.array(X).transpose(0, 2, 1)[None], s.quad(xj).transpose(0, 2, 1)[None]
    def loads(s, x, idx):                          # (loads, 3, n): force on points of piece idx's label, from rest places
        X = np.stack([j[0] for j in s.inv(x)], 1); o = np.zeros((len(s.sc['loads']), 3, len(x)))
        for j, l in enumerate(s.sc['loads'].values()):
            for p in l: m = ((X > np.array(p['box'][0]) - 1e-9) & (X < np.array(p['box'][1]) + 1e-9)).all(1); o[j] += sc.force(p, x).T * m
        return o
    def sweep(s, P, do, batch=60):
        """P: list of (points (c, q, 3), weights (c, q), label) groups; do(x, w, lab, fac, H, X, Q) for each piece"""
        for x, w, lab in P:
            for i in range(0, len(x), batch):
                y = x[i:i + batch]; m, q = y.shape[:2]; t = time.time(); F, H, X, Q = s.point(y.reshape(-1, 3), lab); s.tm['fields'] += time.time() - t
                for e in range(m): k = slice(e * q, (e + 1) * q); do(y[e], w[i + e], lab, F[:, k], H[:, k], X[:, :, k], Q[:, :, k])
    def tables(s):
        kr, nr = pad(s.kr); kb, nb_ = pad(s.kb); kl, nl = pad(s.kl) if s.kl else (np.zeros((3, 4)), np.zeros(3, np.int64)); mark = np.full(s.Ns, -1, np.int64); mark[s.dead0] = -2; return kr, nr, kb, nb_, kl, nl, s.off.astype(np.int64), mark
    def touch(s, P):
        """number only the functions that points of P reach"""
        s.tm = dict(fields=0.); tb = s.tables(); hit = np.zeros(s.Ns, bool); cols = np.zeros(20000, np.int64); G = {}
        def do(x, w, lab, fac, H, X, Q): q = len(x); G.setdefault(q, np.zeros((9, q, 6000))); f = fill(x, fac, H, X, Q, *tb, cols, G[q]); hit[cols[:f]] = True
        s.sweep(P, do); hit |= hit[s.tw]; hit &= ~s.dead; s.dead0 = ~hit; i = np.flatnonzero(hit); s.re = np.full(s.Ns, -1); s.re[i] = np.arange(len(i)); s.fm = np.searchsorted(s.off, i, side='right') - 1; s.tw = s.re[s.tw[i]]; s.sg = s.sg[i]; s.dead = np.zeros(len(i), bool); s.Nl = len(i); s.t0 = s.tm['fields']
    def assemble(s, P):
        N = s.Nl; s.tm = dict(fields=0., functions=0., products=0., put=0.); tb = s.tables(); s.K = {(a, b): np.zeros((N, N)) for a in range(3) for b in range(a, 3)}; nl = len(s.sc['loads']); s.F = np.zeros((3, N, nl)); s.np = 0; s.nfun = [0., 0., 0.]; s.fmax = 0; s.work = 0.; cols = np.zeros(20000, np.int64); r2 = 2**.5; bufs = {}; s.vol = np.zeros(2)
        def do(x, w, lab, fac, H, X, Q):
            t = time.time(); nq = len(x)
            if nq not in bufs: bufs[nq] = np.zeros((9, nq, 6000))
            G = bufs[nq]; f = fill(x, fac, H, X, Q, *tb, cols, G); s.tm['functions'] += time.time() - t; t = time.time(); I = s.re[cols[:f]]; o = np.argsort(I); I = I[o]; g = G[:, :, :f][:, :, o]; s.np += nq; s.vol[lab] += w.sum(); near = lab or np.any(H[:, :, 0] > 0); s.nfun[0] += f * nq; s.nfun[1] += near * f * nq; s.nfun[2] += near * nq; s.fmax = max(s.fmax, f); s.work += nq * f * f
            m = np.sqrt((2 if s.mir else 1) * w * (s.mu if lab else 1.))[:, None]; gx, gy, gz = g[0], g[1], g[2]; xx, yy, zz, xy, xz, yz = [m * g[k] for k in range(3, 9)]; a0, a1, a2 = zz - yy, xx - zz, yy - xx
            R = {(0, 0): (np.concatenate([2 * yz, xz, xy, a0]),) * 2, (1, 1): (np.concatenate([2 * xz, yz, xy, a1]),) * 2, (2, 2): (np.concatenate([2 * xy, xz, yz, a2]),) * 2, (0, 1): (np.concatenate([-2 * yz, -xz, -xy, a0]), np.concatenate([xz, yz, a1, xy])), (0, 2): (np.concatenate([-2 * yz, xz, -xy, -a0]), np.concatenate([xy, a2, yz, xz])), (1, 2): (np.concatenate([-2 * xz, -yz, a1, -xy]), np.concatenate([xy, a2, yz, xz]))}
            if s.al: q = np.sqrt((2 if s.mir else 1) * s.al * w)[:, None]; gx_, gy_, gz_ = q * gx, q * gy, q * gz; E = {(0, 0): ((gy_, gz_),) * 2, (1, 1): ((gx_, gz_),) * 2, (2, 2): ((gx_, gy_),) * 2, (0, 1): ((-gy_,), (gx_,)), (0, 2): ((-gz_,), (gx_,)), (1, 2): ((-gz_,), (gy_,))}; R = {k: (np.concatenate([v[0], *E[k][0]]), np.concatenate([v[1], *E[k][1]])) for k, v in R.items()}
            for k, (A, B) in R.items():
                t1 = time.time(); q = A.T @ B; t2 = time.time(); put(s.K[k], I, q); s.tm['products'] += t2 - t1; s.tm['put'] += time.time() - t2
            if lab:                                # both halves: the mirrored half's load through the partners
                for sd in ((1, -1) if s.mir else (1,)):
                    y = x if sd > 0 else x * [1, -1, 1] + [0, s.room[1], 0]; L = s.loads(y, None) * w; J = I if sd > 0 else s.tw[I]; q = 1. if sd > 0 else s.sg[I][:, None]; e = [gx, sd * gy, gz]
                    for c, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))): np.add.at(s.F[c], J, q * (e[b].T @ L[:, a].T - e[a].T @ L[:, b].T))
        s.sweep(P, do); return s
    def solve(s, shift=1e-12, tol=1e-7, itmax=200, drop=1e-8):
        """flows even and odd in y apart; dense Cholesky of the slightly shifted equations, conjugate gradients on the true ones"""
        nl = s.F.shape[2]; N = s.Nl; s.C = np.zeros((nl, nl)); s.co = np.zeros((3, N, nl)); s.it = 0; s.N = []; s.tm.update(factor=0., solve=0.); s.miss = 0.
        for par in ((1, -1) if s.mir else (1,)):                        # u_y odd for par = 1: A_y even, A_x and A_z odd in y
            sel, sgn = [], []
            fam = [np.flatnonzero(s.fm == k) for k in range(len(s.off))]
            for c in range(3):
                z = s.sg * (par if c == 1 else -par) if s.mir else np.ones(N); i = np.arange(N); dg = np.diag(s.K[c, c]); dg = dg + dg[s.tw]; big = np.zeros(N, bool)
                for k in [k for k in fam if len(k)]: v = dg[k]; big[k] = v > (drop * np.median(v[v > 1e-6 * v.max()]) if v.max() > 0 else 0)      # functions that hardly reach into the water or the body are left out
                ok = ~s.dead & big & ((i < s.tw) | ((i == s.tw) & (z > 0))); sel.append(i[ok]); sgn.append(z[ok])
            n0 = np.r_[0, np.cumsum([len(v) for v in sel])]; A = np.zeros((n0[3], n0[3])); b = np.zeros((n0[3], nl)); fx = [s.tw[v] == v for v in sel]
            for c in range(3):
                i, z = sel[c], sgn[c] * ~fx[c]; b[n0[c]:n0[c + 1]] = s.F[c][i] + z[:, None] * s.F[c][s.tw[i]]
                for e in range(c, 3): j, y = sel[e], sgn[e] * ~fx[e]; k = s.K[c, e]; q = k[np.ix_(i, j)]; t = k[np.ix_(i, s.tw[j])]; t *= y; q += t; t = k[np.ix_(s.tw[i], j)]; t *= z[:, None]; q += t; t = k[np.ix_(s.tw[i], s.tw[j])]; t *= y; t *= z[:, None]; q += t; A[n0[c]:n0[c + 1], n0[e]:n0[e + 1]] = q; A[n0[e]:n0[e + 1], n0[c]:n0[c + 1]] = q.T
            del q, t; dg = np.diag(A).copy(); live = dg > 1e-24 * dg.max(); d = np.where(live, 1 / np.sqrt(np.where(live, dg, 1)), 0); A *= d; A *= d[:, None]; A[np.arange(len(d)), np.arange(len(d))] = 1.; b = d[:, None] * b; s.N.append(int(live.sum())); s.eq = getattr(s, 'eq', []); s.eq.append((A.astype(float), b.copy(), np.concatenate([(s.fm[v] >= s.nf).astype(int) for v in sel]))) if getattr(s, 'keep', 0) else None; t0 = time.time(); L = A.copy(order='F'); L[np.arange(len(d)), np.arange(len(d))] += shift; sh = shift
            while True:
                try: L = la.cho_factor(L, lower=True, overwrite_a=True, check_finite=False); break
                except la.LinAlgError: sh *= 10; L = A.copy(order='F'); L[np.arange(len(d)), np.arange(len(d))] += sh
            s.shift = sh; t1 = time.time(); x = np.zeros_like(b); r = b.copy(); z = la.cho_solve(L, r, check_finite=False); p = z.copy(); rz = (r * z).sum(0); top = rz.copy(); on = top > 1e-18 * top.max(); E = [np.zeros(nl)]; it = 0
            while it < itmax and on.any():
                it += 1; q = A @ p; al = np.where(on, rz / np.where(on, (p * q).sum(0), 1), 0); x += al * p; r -= al * q; z = la.cho_solve(L, r, check_finite=False); m = (r * z).sum(0); p = z + np.where(on, m / np.where(on, rz, 1), 0) * p; rz = np.where(on, m, rz); E.append((b * x).sum(0))
                if it >= 6: on &= np.abs(E[-1] - E[-7]) > tol * np.abs(E[-1])
            s.it = max(s.it, it); s.C += b.T @ x; x = d[:, None] * x
            for c in range(3): i = sel[c]; v = x[n0[c]:n0[c + 1]]; s.co[c][i] += v; k = ~fx[c]; s.co[c][s.tw[i][k]] += sgn[c][k, None] * v[k]
            s.tm['factor'] += t1 - t0; s.tm['solve'] += time.time() - t1; del A, L
        s.C = (s.C + s.C.T) / 2; return s
    def reading(s, P):
        """the solved flow read on other points: losses in water and body, motion, work of the loads"""
        tb = s.tables(); nl = s.F.shape[2]; D = np.zeros((2, nl, nl)); M = np.zeros((nl, nl)); B = np.zeros((nl, nl)); cols = np.zeros(20000, np.int64); bufs = {}; tm = s.tm; s.spot = []; cd = np.diag(s.C); s.tm = dict(fields=0.); r2 = 2**.5; my = np.array([1, -1, 1.]); par = []
        def flow(I, g): c = s.co[:, I]; e = [[g[k] @ c[a] for k in range(9)] for a in range(3)]; (ax, ay, az, axx, ayy, azz, axy, axz, ayz), (bx, by, bz, bxx, byy, bzz, bxy, bxz, byz), (cx, cy, cz, cxx, cyy, czz, cxy, cxz, cyz) = e; return np.stack([cy - bz, az - cx, bx - ay]), np.stack([r2 * (cxy - bxz), r2 * (ayz - cxy), r2 * (bxz - ayz), cyy - byz + axz - cxx, cyz - bzz + bxx - axy, azz - cxz + bxy - ayy])
        def do(x, w, lab, fac, H, X, Q):
            nq = len(x)
            if nq not in bufs: bufs[nq] = np.zeros((9, nq, 6000))
            G = bufs[nq]; f = fill(x, fac, H, X, Q, *tb, cols, G); I = s.re[cols[:f]]; g = G[:, :, :f]
            en = 0.
            for sd in ((1, -1) if s.mir else (1,)):                     # this half and its mirror image
                if sd > 0: u, e = flow(I, g)
                else: J = s.tw[I]; q = s.sg[I]; t = g * q; t[1] *= -1; t[6] *= -1; t[8] *= -1; u, e = flow(J, t)
                W = w * (s.mu if lab else 1.); D[lab] += np.einsum('rqi,rqj,q->ij', e, e, W, optimize=True); M[:] += np.einsum('rqi,rqj,q->ij', u, u, w, optimize=True) / 2; en = en + np.einsum('rqi,rqi,q->i', e, e, W) / cd
                if lab: y = x if sd > 0 else x * my + [0, s.room[1], 0]; B[:] += np.einsum('idq,dqj,q->ij', s.loads(y, None), u, w, optimize=True)
            s.spot.append((float(en.max()), *np.round(w @ x / max(w.sum(), 1e-300), 2).tolist(), lab, float(w.sum())))
        s.sweep(P, do); s.tm = tm; s.spot.sort(reverse=True); E = 2 * s.al * M + D.sum(0); J = s.C - B - B.T + E; d = np.sqrt(np.diag(s.C)); J = J / d / d[:, None]; c = s.C / d / d[:, None]; v, U = np.linalg.eigh(c); k = v > 1e-9 * v.max(); U = U[:, k] / np.sqrt(v[k]); m = np.linalg.eigvalsh(U.T @ J @ U); s.D, s.M = D, M; return dict(one=100 * np.diag(J), mix=100 * m[[0, -1]], books=100 * (np.diag(E) / np.diag(s.C) - 1))
