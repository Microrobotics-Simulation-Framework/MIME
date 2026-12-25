"""Exact cuts with a body: a straight-sided body (inscribed in the disc on which the map is rigid), old fluid outside it
split into triangles that meet the face, corners carried by the map, clipped against the new lattice, products exact.
Unknowns: lattice nodes (field may jump at the face) and the body's speed (own mass); 'held' = every node of a cell
the body touches moves with the body (a crude no-slip space). Worst energy change of any field in one hand-over."""
import sys, json
import numpy as np
from scipy.spatial import Delaunay
import k2, p2, x3
L = x3.L

def area(P):
    P = np.asarray(P); return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))

def tris(body, N, m):
    """triangles of the fluid outside a convex body, by sub-cells of side h / m; nodes shared across sub-cell sides"""
    hs = L / (N * m); nrm = np.roll(body, -1, 0) - body; nrm = np.stack([nrm[:, 1], -nrm[:, 0]], -1)
    out = []; miss = 0.0
    inside = lambda x, t: ((x - body) * nrm).sum(-1).max() < t
    for I in range(N * m):
        for J in range(N * m):
            c = [np.array([(I + a) * hs, (J + b) * hs]) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            K = list(body)
            for ax, v, s in ((0, I * hs, 1), (0, (I + 1) * hs, -1), (1, J * hs, 1), (1, (J + 1) * hs, -1)):
                K = x3.clip(K, ax, v, s) if len(K) > 2 else []
            aK = area(K) if len(K) > 2 else 0.0
            if aK >= hs * hs * (1 - 1e-14): continue
            if len(K) < 3:
                T = [np.array([c[0], c[1], c[2]]), np.array([c[0], c[2], c[3]])]
            else:
                P = [x for x in c if not inside(x, 0.0)] + K
                Q = []
                for x in P:
                    if all(np.abs(x - y).max() > 1e-13 for y in Q): Q.append(x)
                Q = np.array(Q); T = []
                for t in Delaunay((Q - c[0]) / hs).simplices:
                    X = Q[t]; a = area(X)
                    if a < 0: X = X[::-1]; a = -a
                    if a > 1e-16 and not inside(X.mean(0), 0.0): T.append(X)
            miss = max(miss, abs(sum(area(X) for X in T) + aK - hs * hs))
            out += [((I // m, J // m), X) for X in T]
    return out, miss

def quad(P):
    for k in range(1, len(P) - 1):
        e1, e2 = P[k] - P[0], P[k + 1] - P[k]; J2 = abs(e1[0] * e2[1] - e1[1] * e2[0])
        if J2: yield P[0] + x3.S[:, None] * e1 + (x3.S * x3.Tt)[:, None] * e2, x3.QW * J2

def mass(T, N, h):
    M = np.zeros((N * N + 1,) * 2)
    for cell, X in T:
        i = x3.ids(cell, N)
        for y, w in quad(X):
            b = x3.bil(y, cell, h); M[np.ix_(i, i)] += b.T @ (w[:, None] * b)
    return M

def run(N, travel, m, om, rhos, sides=48):
    h = L / N; B, dt = x3.scene(travel, h, om=om); d = B[0]; n2 = N * N
    a = 2 * np.pi * (np.arange(sides) + 0.37) / sides
    b0 = d.c + 0.999 * np.stack([np.cos(a), np.sin(a)], -1); b1 = d.step(b0, dt)
    T0, miss0 = tris(b0, N, m); T1, miss1 = tris(b1, N, m); Ab = area(b0)
    X = np.array([t[1] for t in T0]); Y, res, _ = k2.solve(B, X.reshape(-1, 2), dt, 1e-5, it=40); Y = Y.reshape(X.shape)
    land = float(np.abs(k2.solve(B, b0, dt, 1e-5, it=40)[0] - b1).max())
    M0, M1 = mass(T0, N, h), mass(T1, N, h); C = {p: np.zeros((n2 + 1,) * 2) for p in (0.0, 0.5, 1.0)}
    r = np.array([area(y) / area(x) for x, y in zip(X, Y)]); ink = 0.0
    for (cell, x), z, q in zip(T0, Y, r):
        A = np.stack([x[1] - x[0], x[2] - x[0]], -1); D = np.stack([z[1] - z[0], z[2] - z[0]], -1); back = A @ np.linalg.inv(D); io = x3.ids(cell, N)
        lo = np.floor(z.min(0) / h - 1e-14).astype(int); hi = np.floor(z.max(0) / h + 1e-14).astype(int)
        for i in range(lo[0], hi[0] + 1):
            Pa = x3.clip(x3.clip(list(z), 0, i * h, 1), 0, (i + 1) * h, -1)
            if len(Pa) < 3: continue
            for j in range(lo[1], hi[1] + 1):
                P = x3.clip(x3.clip(Pa, 1, j * h, 1), 1, (j + 1) * h, -1)
                if len(P) < 3: continue
                for y, w in quad(P):
                    ink += w.sum(); K = x3.bil(y, (i, j), h).T @ (w[:, None] * x3.bil(x[0] + (y - z[0]) @ back.T, cell, h))
                    for p in C: C[p][np.ix_(x3.ids((i, j), N), io)] += K * abs(q) ** -p
    def held(T, body):      # nodes of cells the body touches take the body's speed
        g = np.zeros(n2, bool)
        for i in range(N):
            for j in range(N):
                K = list(body)
                for ax, v, s in ((0, i * h, 1), (0, (i + 1) * h, -1), (1, j * h, 1), (1, (j + 1) * h, -1)):
                    K = x3.clip(K, ax, v, s) if len(K) > 2 else []
                if len(K) > 2: g[x3.ids((i, j), N)] = True
        Z = np.zeros((n2 + 1, n2 + 1)); f = np.flatnonzero(~g); Z[f, f] = 1; Z[np.flatnonzero(g), n2] = 1; Z[n2, n2] = 1
        return Z[:, np.r_[f, n2]]
    H = dict(jump=(np.eye(n2 + 1), np.eye(n2 + 1)), held=(held(T0, b0), held(T1, b1)))
    def root(M):
        ev, V = np.linalg.eigh(M); k = ev > 1e-10 * ev[-1]; return V[:, k] / np.sqrt(ev[k])
    out = []; e = np.zeros(n2 + 1); e[-1] = 1; one = np.ones(n2 + 1)
    for rho in rhos:
        o = dict(N=N, travel=travel, m=m, om=om, rho=rho, land=land, res=float(res.max()), miss=max(miss0, miss1), flips=int((r <= 0).sum()), rmin=float(r.min()), rmax=float(r.max()),
                 fill=ink / (L * L - Ab) - 1, pieces=len(T0))
        for sp, (Z0, Z1) in H.items():
            E = rho * Ab * np.outer(e, e); R0, R1 = root(Z0.T @ (M0 + E) @ Z0), root(Z1.T @ (M1 + E) @ Z1)
            for p in C:
                Cz = Z1.T @ (C[p] + E) @ Z0; sv = np.linalg.svd(R1.T @ Cz @ R0, compute_uv=False)
                u0, u1 = np.linalg.lstsq(Z0, one, rcond=None)[0], np.linalg.lstsq(Z1, one, rcond=None)[0]
                o['%s p%.1f' % (sp, p)] = dict(worst=float(sv[0] ** 2 - 1), up=int((sv ** 2 > 1 + 1e-10).sum()), mom=float(np.linalg.norm((u1 @ Cz - u0 @ (Z0.T @ (M0 + E) @ Z0)) @ R0) / L))
        out.append(o); print(o, flush=True)
    return out

if __name__ == '__main__':
    a = sys.argv[1].split(','); R = []
    for t in a[3:]:
        R += run(int(a[0]), float(t), int(a[1]), float(a[2]), (10.0, 0.1, 0.0))
    if len(sys.argv) > 2: json.dump(R, open(sys.argv[2], 'w'))
