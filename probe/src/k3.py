"""Dense-limit model of a wall's end leaving a cell: piece pressures tied across wet lattice faces."""
import numpy as np, itertools
XW, LW, NC, m = 1.4, 0.5, 3, 60
def q2(t):  # 1-D quadratic node functions on (0,1) and slopes
    return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])
def weight(x, y):
    dy = np.minimum(y - 1.0, 0.0); d = np.sqrt((x - XW) ** 2 + dy ** 2) + 1e-300
    gx, gy = (x - XW) / d, dy / d
    return d / (d + LW), LW / (d + LW) ** 2 * gx, LW / (d + LW) ** 2 * gy
def run(pp_split, vel_split, gam, direct=0.0, wall=True, loads=None):
    cut = [(1, 1), (1, 2)] if wall else []
    def pieces(split_tip):
        P = []
        for i, j in itertools.product(range(NC), range(NC)):
            if (i, j) in cut and ((i, j) != (1, 1) or split_tip): P += [(i, j, i, XW), (i, j, XW, i + 1)]
            else: P.append((i, j, i, i + 1.0))
        return P
    VP, PP = pieces(vel_split), pieces(pp_split)
    # velocity numbering: (piece, local node) joined across shared wet edges
    par = {}
    def find(a):
        while par.setdefault(a, a) != a: par[a] = par[par[a]]; a = par[a]
        return a
    def adj(P):
        for a, b in itertools.combinations(range(len(P)), 2):
            (i, j, x0, x1), (k, l, y0, y1) = P[a], P[b]
            if j == l and abs(i - k) == 1:
                lo, hi = (a, b) if i < k else (b, a)
                if abs(P[lo][3] - (P[lo][0] + 1)) < 1e-12 and abs(P[hi][2] - P[hi][0]) < 1e-12: yield lo, hi, 'v', None
            if i == k and abs(j - l) == 1:
                s0, s1 = max(x0, y0), min(x1, y1)
                if s1 - s0 > 1e-12: yield (a, b, 'h', (s0, s1)) if j < l else (b, a, 'h', (s0, s1))
    for a, b, kind, seg in adj(VP):
        for t in range(3):
            if kind == 'v': par[find((a, 2, t))] = find((b, 0, t))      # node (ix, iy)
            else: par[find((a, t, 2))] = find((b, t, 0))
    ids = {}
    def vid(p, ix, iy): return ids.setdefault(find((p, ix, iy)), len(ids))
    for p in range(len(VP)):
        for ix in range(3):
            for iy in range(3): vid(p, ix, iy)
    nv = len(ids); npr = 4 * len(PP)
    M = np.zeros((2 * nv, 2 * nv)); F = None; B = np.zeros((npr, 2 * nv)); C = np.zeros((npr, npr))
    t = (np.arange(m) + .5) / m; T1, T2 = np.meshgrid(t, t, indexing='ij'); wq = 1.0 / m / m
    N1, D1 = q2(t)
    loads = loads or [lambda x, y: (1 + 0 * x, 0 * x), lambda x, y: (0 * x, 1 + 0 * x), lambda x, y: (y - 1.5, 1.5 - x)]
    F = np.zeros((len(loads), 2 * nv)); W2 = np.zeros(len(loads))
    for p, (i, j, x0, x1) in enumerate(VP):
        x, y = i + T1, j + T2; ins = ((x > x0) & (x < x1)).ravel()
        w, wx, wy = weight(x, y) if wall else (1 + 0 * x, 0 * x, 0 * x)
        Phi = np.zeros((9, m * m)); Div = np.zeros((2, 9, m * m)); dof = []
        for ix in range(3):
            for iy in range(3):
                n = ix * 3 + iy; f = np.outer(N1[ix], N1[iy]); fx = np.outer(D1[ix], N1[iy]); fy = np.outer(N1[ix], D1[iy])
                Phi[n] = (w * f).ravel(); Div[0, n] = (wx * f + w * fx).ravel(); Div[1, n] = (wy * f + w * fy).ravel(); dof.append(vid(p, ix, iy))
        dof = np.array(dof); Phi = Phi[:, ins]; Div = Div[:, :, ins]
        G = Phi @ Phi.T * wq
        for c in range(2): M[np.ix_(c * nv + dof, c * nv + dof)] += G
        for k, L in enumerate(loads):
            lx, ly = L(x, y); F[k, dof] += Phi @ lx.ravel()[ins] * wq; F[k, nv + dof] += Phi @ ly.ravel()[ins] * wq
            W2[k] += ((lx ** 2 + ly ** 2).ravel()[ins]).sum() * wq
        # pressure pieces that hold these points
        for r, (k_, l_, y0, y1) in enumerate(PP):
            if (k_, l_) != (i, j): continue
            xs = x.ravel()[ins]; sel = (xs > y0) & (xs < y1)
            if not sel.any(): continue
            a, b = (x.ravel()[ins] - i)[sel], (y.ravel()[ins] - j)[sel]
            Q = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
            for c in range(2): B[np.ix_(4 * r + np.arange(4), c * nv + dof)] += Q @ Div[c][:, sel].T * wq
    gp, gw = np.polynomial.legendre.leggauss(3)
    def bil(P, x, y):
        a, b = x - P[0], y - P[1]; return np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
    def tie(a, b, pts, wts, g):
        J = np.zeros((len(wts), npr))
        for q, (x, y) in enumerate(pts): J[q, 4 * a:4 * a + 4] = bil(PP[a], x, y); J[q, 4 * b:4 * b + 4] -= bil(PP[b], x, y)
        return g * (J * wts[:, None]).T @ J
    for a, b, kind, seg in adj(PP):
        if kind == 'v': xx = PP[b][0]; pts = [(xx, PP[a][1] + (s + 1) / 2) for s in gp]; wts = gw / 2
        else: s0, s1 = seg; yy = PP[b][1]; pts = [(s0 + (s1 - s0) * (s + 1) / 2, yy) for s in gp]; wts = gw * (s1 - s0) / 2
        C += tie(a, b, pts, wts, gam)
    if direct and pp_split:
        a, b = [r for r, P in enumerate(PP) if P[:2] == (1, 1)]
    if direct and pp_split:   # exact control: the two sides' pressures made one
        T = np.eye(npr); T[:, 4 * a:4 * a + 4] += T[:, 4 * b:4 * b + 4]; T = np.delete(T, 4 * b + np.arange(4), axis=1)
        B = T.T @ B; C = T.T @ C @ T; npr = B.shape[0]
    sc = 1 / np.sqrt(1 + gam); K = np.block([[M, sc * B.T], [sc * B, -sc * sc * C]])
    out = []
    for k in range(len(loads)):
        sol = np.linalg.lstsq(K, np.concatenate([F[k], np.zeros(npr)]), rcond=1e-12)[0]
        out.append(.5 * W2[k] - .5 * F[k] @ sol[:2 * nv])
    return np.array(out)
if __name__ == "__main__":
    np.set_printoptions(linewidth=200, precision=4)
    print("control 2, no wall, loads without divergence: energies", run(False, False, 1.0, wall=False))
    for gam in (.05, 1., 10., 100., 1e3, 1e6):
        A = run(True, True, gam); Bp = run(False, True, gam); B1 = run(False, False, gam); D = run(True, True, gam, direct=1)
        print("gam %-7g least energy after %s | step, pressure part %s | step, with one velocity copy before %s | control (after with the two sides' pressures made one) - before, relative %s"
              % (gam, A, (A - Bp) / A, (A - B1) / A, (D - Bp) / A))
