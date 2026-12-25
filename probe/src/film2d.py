"""2-D Stokes in a film strip 0 < y < g(x), -a < x < a, bottom wall fixed, top wall moving with (0,-1),
open (traction-free) ends.  Three independent discretisations on the same leaves along x, one leaf across:
 P: a model of a weighted mixed method: velocity = lift + eta(1-eta) * (C0 quadratic in x) * eta^j, rows 1, x, y a leaf
 S: stream function (C1 cubic in x): exactly divergence-free, conforming -> upper bound on the force
 A: Airy stress function (C1 cubic in x): exactly equilibrated -> lower bound on the force
Own code; a model, not the method."""
import numpy as np
GX, GW = np.polynomial.legendre.leggauss(6)
EX, EW = np.polynomial.legendre.leggauss(10); EX = (EX + 1) / 2; EW = EW / 2

def xq(a, b, lmax):
    n = max(2, int(np.ceil((b - a) / lmax)))
    e = np.linspace(a, b, n + 1)
    x = (e[:-1, None] + e[1:, None]) / 2 + (e[1:, None] - e[:-1, None]) / 2 * GX[None, :]
    w = (e[1:, None] - e[:-1, None]) / 2 * GW[None, :]
    return x.ravel(), w.ravel()

def quad3(a, b, x):
    L = b - a; t = (x - a) / L
    N = np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
    N1 = np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / L
    N2 = np.array([4 + 0 * t, -8 + 0 * t, 4 + 0 * t]) / L ** 2
    return N, N1, N2

def herm(a, b, x):
    L = b - a; t = (x - a) / L
    N = np.array([1 - 3 * t ** 2 + 2 * t ** 3, L * (t - 2 * t ** 2 + t ** 3), 3 * t ** 2 - 2 * t ** 3, L * (t ** 3 - t ** 2)])
    N1 = np.array([(-6 * t + 6 * t ** 2) / L, 1 - 4 * t + 3 * t ** 2, (6 * t - 6 * t ** 2) / L, 3 * t ** 2 - 2 * t])
    N2 = np.array([(-6 + 12 * t) / L ** 2, (-4 + 6 * t) / L, (6 - 12 * t) / L ** 2, (6 * t - 2) / L])
    return N, N1, N2

def tder(X, X1, X2, E, eta, g, g1, g2):
    """derivatives of T = X(x) E(eta), eta = y / g(x).  X*: (nx,), E: poly1d, eta: (ne,), g*: (nx,).  Returns dict of (nx, ne)."""
    e0 = E(eta)[None, :]; e1 = E.deriv(1)(eta)[None, :]; e2 = E.deriv(2)(eta)[None, :]
    et = eta[None, :]; G = g[:, None]; G1 = g1[:, None]; G2 = g2[:, None]
    ex = -et * G1 / G; ey = 1 / G; exx = -et * G2 / G + 2 * et * G1 ** 2 / G ** 2; exy = -G1 / G ** 2
    X = X[:, None]; X1 = X1[:, None]; X2 = X2[:, None]
    return dict(v=X * e0, x=X1 * e0 + X * e1 * ex, y=X * e1 * ey,
                xx=X2 * e0 + 2 * X1 * e1 * ex + X * (e2 * ex ** 2 + e1 * exx),
                xy=X1 * e1 * ey + X * (e2 * ex * ey + e1 * exy), yy=X * e2 * ey ** 2)

P1 = np.poly1d
ETA = P1([1, 0]); ONE = P1([1.0])

def kkt(K, B, rhs_k, rhs_b):
    d = np.sqrt(np.maximum(np.diag(K), 1e-300)); Ks = K / d[:, None] / d[None, :]
    if B is None or len(B) == 0:
        return np.linalg.lstsq(Ks, rhs_k / d, rcond=1e-14)[0] / d
    Bs = B / d[None, :]; s = np.abs(Bs).max(1); s[s == 0] = 1; Bs = Bs / s[:, None]
    n = len(d); m = len(Bs)
    A = np.block([[Ks, Bs.T], [Bs, np.zeros((m, m))]])
    return np.linalg.lstsq(A, np.concatenate([rhs_k / d, rhs_b / s]), rcond=1e-14)[0][:n] / d

def solve_P(G, leaves, lam, nj=3, lift=ETA, dropmid=()):
    g, g1, g2 = G; nl = len(leaves); nx = 2 * nl + 1; nd = 2 * nx * nj  # comp, j, node
    K = np.zeros((nd + 1, nd + 1)); B = np.zeros((3 * nl, nd + 1))
    Es = [ETA ** (1 + j) * (1 - ETA) for j in range(nj)]
    for k, (a, b) in enumerate(leaves):
        x, w = xq(a, b, lam / 12); gg, gg1, gg2 = g(x), g1(x), g2(x)
        N, N1, N2 = quad3(a, b, x); W = (w * gg)[:, None] * EW[None, :]
        cols = []; fe = []; dv = []
        for comp in range(2):
            for j in range(nj):
                for i in range(3):
                    T = tder(N[i], N1[i], N2[i], Es[j], EX, gg, gg1, gg2)
                    cols.append((comp * nj + j) * nx + 2 * k + i)
                    if comp == 0: fe.append((T['x'], 0 * T['x'], T['y'] / np.sqrt(2))); dv.append(T['x'])
                    else: fe.append((0 * T['x'], T['y'], T['x'] / np.sqrt(2))); dv.append(T['y'])
        T = tder(-np.ones_like(x), 0 * x, 0 * x, lift, EX, gg, gg1, gg2)   # lift: u_y = -lift(eta)
        cols.append(nd); fe.append((0 * T['x'], T['y'], T['x'] / np.sqrt(2))); dv.append(T['y'])
        Fm = np.array([[f.ravel() for f in c] for c in fe])           # (nb, 3, nq)
        K[np.ix_(cols, cols)] += 2 * np.einsum('aiq,biq,q->ab', Fm, Fm, W.ravel())
        Dm = np.array([d.ravel() for d in dv]); xc = (a + b) / 2
        yy = (gg[:, None] * EX[None, :]).ravel(); xx = (x[:, None] + 0 * EX[None, :]).ravel()
        for r, wt in enumerate((np.ones_like(xx), xx - xc, yy)):
            B[3 * k + r, cols] += Dm @ (W.ravel() * wt)
    gone = set((c * nj + j) * nx + 2 * k + 1 for k in dropmid for c in range(2) for j in range(nj))
    keep = np.array([i for i in range(nd) if i not in gone])
    uu = np.zeros(nd + 1); uu[nd] = 1.0
    uu[keep] = kkt(K[np.ix_(keep, keep)], B[:, keep], -K[keep, nd], -B[:, nd])
    return float(uu @ K @ uu), np.abs(B @ uu).max()

def solve_S(G, leaves, lam, nj=3, blend=None):
    g, g1, g2 = G; nl = len(leaves); nx = 2 * (nl + 1); nd = nx * nj + 1
    Bl = blend if blend is not None else 3 * ETA ** 2 - 2 * ETA ** 3
    Es = [ETA ** (2 + j) * (1 - ETA) ** 2 for j in range(nj)]
    K = np.zeros((nd + 1, nd + 1))
    for k, (a, b) in enumerate(leaves):
        x, w = xq(a, b, lam / 12); gg, gg1, gg2 = g(x), g1(x), g2(x)
        N, N1, N2 = herm(a, b, x); W = ((w * gg)[:, None] * EW[None, :]).ravel()
        cols = []; fe = []
        def add(T, c):
            cols.append(c); fe.append(np.array([2 * T['xy'].ravel(), (T['yy'] - T['xx']).ravel()]))
        for j in range(nj):
            for i in range(4):
                add(tder(N[i], N1[i], N2[i], Es[j], EX, gg, gg1, gg2), j * nx + 2 * k + i)
        add(tder(np.ones_like(x), 0 * x, 0 * x, Bl, EX, gg, gg1, gg2), nd - 1)
        add(tder(x, np.ones_like(x), 0 * x, Bl, EX, gg, gg1, gg2), nd)
        Fm = np.array(fe)
        K[np.ix_(cols, cols)] += np.einsum('aiq,biq,q->ab', Fm, Fm, W)
    u = kkt(K[:nd, :nd], None, -K[:nd, nd], None)
    uu = np.append(u, 1.0)
    return float(uu @ K @ uu)

def solve_A(G, leaves, lam, J=4):
    g, g1, g2 = G; nl = len(leaves); nx = 2 * (nl + 1); nd = nx * (J + 1)
    Es = [ETA ** j if j else ONE for j in range(J + 1)]
    Q = np.zeros((nd, nd)); bvec = np.zeros(nd)
    for k, (a, b) in enumerate(leaves):
        x, w = xq(a, b, lam / 12); gg, gg1, gg2 = g(x), g1(x), g2(x)
        N, N1, N2 = herm(a, b, x); W = ((w * gg)[:, None] * EW[None, :]).ravel()
        cols = []; fe = []
        for j in range(J + 1):
            for i in range(4):
                T = tder(N[i], N1[i], N2[i], Es[j], EX, gg, gg1, gg2)
                cols.append(j * nx + 2 * k + i)
                fe.append(np.array([(T['yy'] - T['xx']).ravel() / np.sqrt(2), np.sqrt(2) * T['xy'].ravel()]))
        Fm = np.array(fe)
        Q[np.ix_(cols, cols)] += 0.5 * np.einsum('aiq,biq,q->ab', Fm, Fm, W)
    C = []
    for (k, xe, sgn) in ((0, leaves[0][0], -1.0), (nl - 1, leaves[-1][1], 1.0)):
        a, b = leaves[k]; xe_ = np.array([xe]); N, N1, N2 = herm(a, b, xe_)
        ge, ge1 = g(xe_)[0], g1(xe_)[0]
        for j in range(J + 1):
            for i in range(4):
                c = j * nx + 2 * k + i
                # phi_x at the top corner (eta = 1): X' E + X E' eta_x
                bvec[c] += -sgn * (N1[i, 0] * 1.0 + N[i, 0] * j * (-ge1 / ge))
        for j in range(1, J + 1):
            for (arr, fac) in ((N, 1.0), (N1, 1.0)):
                if j == 1 and arr is N: continue
                row = np.zeros(nd)
                for i in range(4):
                    row[j * nx + 2 * k + i] = arr[i, 0]
                if j == 1:
                    for i in range(4): row[j * nx + 2 * k + i] = N1[i, 0] / ge - N[i, 0] * ge1 / ge ** 2
                C.append(row)
    C = np.array(C)
    f = kkt(Q, C, bvec, np.zeros(len(C)))
    return float(bvec @ f), float(2 * bvec @ f - f @ Q @ f), np.abs(C @ f).max()

def leaves_uniform(xa, xb, H, shift):
    k0 = np.floor((xa - shift) / H)
    e = shift + H * np.arange(k0, k0 + (xb - xa) / H + 3)
    e = e[(e > xa + 1e-13) & (e < xb - 1e-13)]
    e = np.concatenate([[xa], e, [xb]])
    return list(zip(e[:-1], e[1:]))

def wavy(g0, eps, lam, ph):
    k = 2 * np.pi / lam
    return (lambda x: g0 * (1 + eps * np.sin(k * x + ph)), lambda x: g0 * eps * k * np.cos(k * x + ph),
            lambda x: -g0 * eps * k * k * np.sin(k * x + ph))

def reynolds(G, xa, xb, n=200000):
    x = np.linspace(xa, xb, n + 1); xm = (x[1:] + x[:-1]) / 2; dx = x[1] - x[0]; g = G[0](xm)
    I0 = (dx / g ** 3).sum(); I1 = (dx * xm / g ** 3).sum(); I2 = (dx * xm ** 2 / g ** 3).sum()
    return 12 * (I2 - I1 ** 2 / I0)

def grade_ends(leaves, size):
    """split the two end leaves towards the open ends until the last piece is at most `size` (a dual mesh only)."""
    lv = list(leaves)
    a, b = lv[0]; head = []
    while b - a > size:
        m = (a + b) / 2; head.append((m, b)); b = m
    head.append((a, b)); head.reverse()
    a, b = lv[-1]; tail = []
    while b - a > size:
        m = (a + b) / 2; tail.append((a, m)); a = m
    tail.append((a, b))
    return head + lv[1:-1] + tail

def solve_D(G, leaves, lam):
    """Equilibrated stress with the pressure as the first unknown:
    s_xx = -P(x), s_xy = t(x) + P'(x) y, s_yy = -R(x) - t'(x) y - P''(x) y^2 / 2  (exactly divergence-free for any P in C1, t in C0, R).
    Ends: P = 0, P' = 0, t = 0.  Lower bound L = max 2 W - Q with W = int R dx."""
    g = G[0]; nl = len(leaves); nP = 2 * (nl + 1); nt = 2 * nl + 1; nR = 4 * nl; nd = nP + nt + nR
    Q = np.zeros((nd, nd)); bvec = np.zeros(nd)
    for k, (a, b) in enumerate(leaves):
        x, w = xq(a, b, lam / 12); gg = g(x)
        H0, H1, H2 = herm(a, b, x); N, N1, N2 = quad3(a, b, x)
        y = gg[:, None] * EX[None, :]; W = ((w * gg)[:, None] * EW[None, :]).ravel()
        cols = []; fe = []
        for i in range(4):   # P
            cols.append(2 * k + i)
            fe.append(np.array([((-H0[i][:, None] + H2[i][:, None] * y ** 2 / 2) / 2).ravel(), (H1[i][:, None] * y).ravel()]))
        for i in range(3):   # t
            cols.append(nP + 2 * k + i)
            fe.append(np.array([(N1[i][:, None] * y / 2).ravel(), (N[i][:, None] + 0 * y).ravel()]))
        for i in range(4):   # R
            cols.append(nP + nt + 4 * k + i)
            fe.append(np.array([(H0[i][:, None] / 2 + 0 * y).ravel(), (0 * y).ravel()]))
            bvec[nP + nt + 4 * k + i] += (w * H0[i]).sum()
        Fm = np.array(fe)
        Q[np.ix_(cols, cols)] += np.einsum('aiq,biq,q->ab', Fm, Fm, W)
    fix = [0, 1, nP - 2, nP - 1, nP, nP + nt - 1]
    keep = np.array([i for i in range(nd) if i not in fix])
    f = np.zeros(nd); f[keep] = kkt(Q[np.ix_(keep, keep)], None, bvec[keep], None)
    return float(bvec @ f), float(2 * bvec @ f - f @ Q @ f)


def solve_Dm(G, leaves, lam, m=3):
    """As solve_D with more terms across: s_xy = t0 + sum_j T_j'(x) y^j, s_xx = -sum_j j T_j y^(j-1),
    s_yy = -R - t0' y - sum_j T_j'' y^(j+1)/(j+1), j = 1..m (T_j in C1, zero with zero slope at the ends)."""
    g = G[0]; g0 = g(np.array([0.0]))[0]; nl = len(leaves); nH = 2 * (nl + 1); nt = 2 * nl + 1; nR = 4 * nl; nd = m * nH + nt + nR
    Q = np.zeros((nd, nd)); bvec = np.zeros(nd)
    for k, (a, b) in enumerate(leaves):
        x, w = xq(a, b, lam / 12); gg = g(x)
        H0, H1, H2 = herm(a, b, x); N, N1, N2 = quad3(a, b, x)
        y = gg[:, None] * EX[None, :] / g0; W = ((w * gg)[:, None] * EW[None, :]).ravel()
        cols = []; fe = []
        for j in range(1, m + 1):
            for i in range(4):
                cols.append((j - 1) * nH + 2 * k + i)
                sxx = -j * H0[i][:, None] * y ** (j - 1) / g0; syy = -H2[i][:, None] * y ** (j + 1) * g0 / (j + 1)
                fe.append(np.array([((sxx - syy) / 2).ravel(), (H1[i][:, None] * y ** j).ravel()]))
        for i in range(3):
            cols.append(m * nH + 2 * k + i)
            fe.append(np.array([(N1[i][:, None] * y * g0 / 2).ravel(), (N[i][:, None] + 0 * y).ravel()]))
        for i in range(4):
            cols.append(m * nH + nt + 4 * k + i)
            fe.append(np.array([(H0[i][:, None] / 2 + 0 * y).ravel(), (0 * y).ravel()]))
            bvec[m * nH + nt + 4 * k + i] += (w * H0[i]).sum()
        Fm = np.array(fe)
        Q[np.ix_(cols, cols)] += np.einsum('aiq,biq,q->ab', Fm, Fm, W)
    fix = [m * nH, m * nH + nt - 1]
    for j in range(m): fix += [j * nH, j * nH + 1, j * nH + nH - 2, j * nH + nH - 1]
    keep = np.array([i for i in range(nd) if i not in fix])
    f = np.zeros(nd); f[keep] = kkt(Q[np.ix_(keep, keep)], None, bvec[keep], None)
    return float(bvec @ f), float(2 * bvec @ f - f @ Q @ f)
