"""The hand-over with straight carried pieces and exact cuts (part x), and with a body in the box (part b).
x: each old cell is split into 2 m^2 triangles; corners go by the volume-keeping map; the carried triangles are
   clipped against the lattice; every product integrated exactly. Weight of a piece r^-p, r = area ratio.
b: field = (1 - c) * lattice + c * U, c = 1 on the disc, falling over one cell; body mass = density * area.
   'read': the old field on the whole box read at the new points, excess mass on the body row.
   'map': old fluid points pushed by the map, the body's own mass kept with its own speed.
For each: the largest relative energy change of ANY field of the space in one hand-over, and the momentum defect."""
import sys, json
import numpy as np, scipy.sparse as sp, scipy.linalg as la
import k2, p2

L = 8.0

def scene(travel, h, band=1.5, om=0.5):
    U = np.array([1.0, 0.3]); U /= np.linalg.norm(U); dt = travel * h
    B = p2.Scene([k2.Disc((3.9, 4.1), 1.0, U, om)]); B.band = band; B[0].mid(dt)
    return B, dt

def clip(P, ax, v, sg):
    out = []
    for k in range(len(P)):
        a, b = P[k - 1], P[k]; da, db = sg * (a[ax] - v), sg * (b[ax] - v)
        if (da >= 0) != (db >= 0):
            t = da / (da - db); c = a + t * (b - a); c[ax] = v; out.append(c)
        if db >= 0: out.append(b)
    return out

g, gw = np.polynomial.legendre.leggauss(4); g = (g + 1) / 2; gw = gw / 2
S, Tt = np.meshgrid(g, g, indexing='ij'); QW = (np.outer(gw, gw) * S).ravel(); S = S.ravel(); Tt = Tt.ravel()

def bil(x, i, h):           # the four functions of cell i at points x
    a = x[:, 0] / h - i[0]; b = x[:, 1] / h - i[1]
    return np.stack([(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b], -1)

def ids(i, N):
    return [((i[0] + a) % N) * N + (i[1] + b) % N for a in (0, 1) for b in (0, 1)]

def partx(N, travel, m):
    h = L / N; B, dt = scene(travel, h)
    c = np.arange(N * m + 1) * h / m; G = np.stack(np.meshgrid(c, c, indexing='ij'), -1)
    Y, res, _ = k2.solve(B, G.reshape(-1, 2), dt, 1e-5, it=40); Y = Y.reshape(G.shape)
    n2 = N * N; C = {p: np.zeros((n2, n2)) for p in (0.0, 0.5, 1.0)}; rs = []; tot = 0.0; pieces = 0
    for I in range(N * m):
        for J in range(N * m):
            for tri in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
                X = np.array([G[I + a, J + b] for a, b in tri]); Z = np.array([Y[I + a, J + b] for a, b in tri])
                A = np.stack([X[1] - X[0], X[2] - X[0]], -1); D = np.stack([Z[1] - Z[0], Z[2] - Z[0]], -1)
                r = np.linalg.det(D) / np.linalg.det(A); rs.append(r); back = A @ np.linalg.inv(D)
                old = (I // m, J // m); io = ids(old, N)
                lo = np.floor(Z.min(0) / h - 1e-14).astype(int); hi = np.floor(Z.max(0) / h + 1e-14).astype(int)
                for a in range(lo[0], hi[0] + 1):
                    Pa = clip(clip(list(Z), 0, a * h, 1), 0, (a + 1) * h, -1)
                    if len(Pa) < 3: continue
                    for b in range(lo[1], hi[1] + 1):
                        P = clip(clip(Pa, 1, b * h, 1), 1, (b + 1) * h, -1)
                        if len(P) < 3: continue
                        pieces += 1
                        for k in range(1, len(P) - 1):
                            e1, e2 = P[k] - P[0], P[k + 1] - P[k]
                            J2 = abs(e1[0] * e2[1] - e1[1] * e2[0])
                            if J2 == 0: continue
                            y = P[0] + S[:, None] * e1 + (S * Tt)[:, None] * e2; w = QW * J2; tot += w.sum()
                            K = bil(y, (a, b), h).T @ (w[:, None] * bil(X[0] + (y - Z[0]) @ back.T, old, h))
                            for p in C: C[p][np.ix_(ids((a, b), N), io)] += K * r ** -p
    y2, w2 = p2.gauss(N, h, 2); P2 = p2.interp(y2, N, h); M = (P2.T @ sp.diags(w2) @ P2).toarray()
    rs = np.array(rs); one = np.ones(n2)
    q = np.sin(2 * np.pi * (np.arange(N)[:, None] + 2 * np.arange(N)[None, :]) / N).ravel() + 0.5
    out = dict(part='x', N=N, travel=travel, m=m, res=float(res.max()), rmin=float(rs.min()), rmax=float(rs.max()), area=float(tot / L ** 2 - 1), pieces=pieces)
    for p in C:
        T = np.linalg.solve(M, C[p]); ev = la.eigh(T.T @ M @ T, M, eigvals_only=True)
        out['p%.1f' % p] = dict(worst=float(ev[-1] - 1), n_up=int((ev > 1 + 1e-12).sum()), mom_worst=float(np.abs(one @ C[p] - one @ M).max() / h ** 2),
                                mom_smooth=float(one @ C[p] @ q / (one @ M @ q) - 1), dE_smooth=float((T @ q) @ M @ (T @ q) / (q @ M @ q) - 1))
    return out

def partb(N, travel, n, rho, om=0.0, slip=False):
    h = L / N; B, dt = scene(travel, h, om=om); d = B[0]; pts, wq = p2.gauss(N, h, n)
    c0 = d.c.copy(); c1 = d.c + dt * d.U; R = d.R; Ab = np.pi * R * R; n2 = N * N
    def space(x, c):        # field functions of the space with the disc at c, at points x
        r = np.hypot(x[:, 0] - c[0], x[:, 1] - c[1]) - R
        ch = (r <= 0) * 1.0 if slip else k2.f(np.clip(1 - r / h, 0, 1))    # slip: the field may jump at the face
        return sp.hstack([sp.diags(1 - ch) @ p2.interp(x % L, N, h), sp.csr_matrix(ch[:, None])]).tocsr(), r > 0
    F0, f0 = space(pts, c0); F1, f1 = space(pts, c1); W = sp.diags(wq); e = np.zeros(n2 + 1); e[-1] = 1
    def mass(F, fl):        # fluid points at density 1, the body's own mass on its row
        return (F.T @ sp.diags(wq * fl) @ F).toarray() + rho * Ab * np.outer(e, e)
    M0, M1 = mass(F0, f0), mass(F1, f1)
    ex = (rho - 1) * Ab
    out = dict(part='b', slip=slip, N=N, travel=travel, n=n, rho=rho, om=om, swept_over_mass=float((wq * (~f1 & f0)).sum() / max(rho * Ab, 1e-300)))
    z, res, _ = k2.solve(B, pts[f0], dt, 1e-5, it=40); out['res'] = float(res.max())
    F1z, ok = space(z, c1); out['landed_inside'] = int((~ok).sum())
    M0r = (F0.T @ W @ F0).toarray() + ex * np.outer(e, e); M1r = (F1.T @ W @ F1).toarray() + ex * np.outer(e, e)
    forms = dict(read=(M0r, M1r, (F1.T @ W @ F0).toarray() + ex * np.outer(e, e)),
                 map=(M0, M1, (F1z.T @ sp.diags(wq[f0]) @ F0[np.flatnonzero(f0)]).toarray() + rho * Ab * np.outer(e, e)))
    one = np.ones(n2 + 1)
    def root(M):
        ev, V = np.linalg.eigh(M); k = ev > 1e-9 * ev[-1]
        return V[:, k] / np.sqrt(ev[k]), int((ev < -1e-9 * ev[-1]).sum())
    for name, (A0, A1, C) in forms.items():
        H0, neg0 = root(A0); H1, neg1 = root(A1)
        sv = np.linalg.svd(H1.T @ C @ H0, compute_uv=False)
        out[name] = dict(worst=float(sv[0] ** 2 - 1), n_up=int((sv ** 2 > 1 + 1e-10).sum()), neg=[neg0, neg1], mom_worst=float(np.abs((one @ C - one @ A0) @ H0).max()))
    return out

if __name__ == '__main__':
    a = sys.argv[1].split(','); res = []
    if a[0] == 'x':
        for t in a[3:]:
            res.append(partx(int(a[1]), float(t), int(a[2]))); print(res[-1], flush=True)
    else:
        for n in a[2].split('/'):
            for t in a[3:]:
                for rho in (10.0, 1.0, 0.5, 0.1, 0.02, 0.0):
                    res.append(partb(int(a[1]), float(t), int(n), rho, slip=a[0] == 'j')); print(res[-1], flush=True)
    json.dump(res, open(sys.argv[2], 'w'))
