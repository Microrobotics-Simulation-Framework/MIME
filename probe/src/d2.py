"""Transport of a scalar by a given steady divergence-free flow on a periodic bilinear lattice.
P: skew Galerkin transport, Crank-Nicolson. M: the same with (flow - map velocity), then the carry
of p2 (old Gauss points pushed by the volume-keeping map of k2). No pressure, no faces."""
import sys, json
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import k2, p2

L = 8.0

def dinterp(x, N, h):
    """sparse matrices of d/dx and d/dy of the periodic bilinear functions at points x"""
    s = x / h; i = np.floor(s).astype(int); t = s - i
    r = np.arange(len(x)); out = []
    for ax in (0, 1):
        rows, cols, vals = [], [], []
        for a in (0, 1):
            for b in (0, 1):
                wa = (1.0 if a else -1.0) / h if ax == 0 else (t[:, 0] if a else 1 - t[:, 0])
                wb = (1.0 if b else -1.0) / h if ax == 1 else (t[:, 1] if b else 1 - t[:, 1])
                rows.append(r); cols.append(((i[:, 0] + a) % N) * N + (i[:, 1] + b) % N); vals.append(wa * wb * np.ones(len(x)))
        out.append(sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(x), N * N)))
    return out

def flow(x):
    k = 2 * np.pi / L
    return 0.5 * np.stack([np.sin(k * x[:, 0]) * np.cos(k * x[:, 1]), -np.cos(k * x[:, 0]) * np.sin(k * x[:, 1])], -1)

def start(N, kind, rng):
    c = np.arange(N) * L / N; X, Y = np.meshgrid(c, c, indexing='ij'); k = 2 * np.pi / L
    if kind == 'rough':
        return rng.normal(size=N * N)
    return (np.sin(k * (X + 2 * Y)) + 0.5 * np.cos(3 * k * X) * np.sin(2 * k * Y)).ravel()

def run(N, steps, rule, band=1.5, n=10, kind='smooth', T=3.0, speed=1.0, seed=1, it=14):
    h = L / N; dt = T / steps; rng = np.random.default_rng(seed)
    g3, w3 = p2.gauss(N, h, 3); P3 = p2.interp(g3, N, h); Gx, Gy = dinterp(g3, N, h)
    g2, w2 = p2.gauss(N, h, 2); P2 = p2.interp(g2, N, h)
    M = (P2.T @ sp.diags(w2) @ P2).tocsc(); Mlu = spl.splu(M)
    q = start(N, kind, rng); E0 = q @ (M @ q); P0 = (M @ q).sum()
    U = speed * np.array([1.0, 0.3]) / np.hypot(1.0, 0.3)
    disc = k2.Disc((2.5, 4.1), 1.0, U, 0.5 * speed); B = p2.Scene([disc]); B.band = band
    pts, wq = p2.gauss(N, h, n); Pq = p2.interp(pts, N, h)
    u3 = flow(g3)
    def tr(v):
        K = P3.T @ sp.diags(w3 * v[:, 0]) @ Gx + P3.T @ sp.diags(w3 * v[:, 1]) @ Gy
        return ((K - K.T) / 2).tocsc()
    if rule == 'P':
        S = tr(u3); lu = spl.splu((M + dt / 2 * S).tocsc()); R = (M - dt / 2 * S).tocsc()
    Emax, up, hmax, tmax = 0.0, 0, 0.0, 0.0
    for s in range(steps):
        if rule == 'P':
            q = lu.solve(R @ q)
        else:
            disc.mid(dt)
            S = tr(u3 - k2.w(B, g3))
            hs = 0.5 if rule == 'S' else 1.0      # rule S: half transport, carry, half transport
            Alu = spl.splu((M + hs * dt / 2 * S).tocsc())
            q1 = Alu.solve((M - hs * dt / 2 * S) @ q)
            Ea = q1 @ (M @ q1)
            near = disc.dist(pts).real < band + 2 * dt * speed + 1e-9
            z = pts.copy()
            if near.any():
                z[near] = k2.solve(B, pts[near], dt, 1e-5, it=it)[0]
            C = p2.interp(z % L, N, h).T @ sp.diags(wq) @ Pq
            q = Mlu.solve(C @ q1)
            Eb = q @ (M @ q)
            if rule == 'S':
                q = Alu.solve((M - hs * dt / 2 * S) @ q)
            up += Eb > Ea * (1 + 1e-13); hmax = max(hmax, Eb / Ea - 1); tmax = max(tmax, abs(Ea / (q1 * 0 + 1) @ (M @ (q1 * 0 + 1)) * 0))
            disc.c = disc.c + dt * disc.U
        Emax = max(Emax, q @ (M @ q) / E0 - 1)
    return q, dict(N=N, steps=steps, rule=rule, band=band, n=n, kind=kind, speed=speed, Eend=float(q @ (M @ q) / E0 - 1), Emax=float(Emax), up=int(up), hand_max=float(hmax),
                   mom=float(abs((M @ q).sum() - P0) / np.sqrt(E0 * L * L)))

if __name__ == '__main__':
    spec, out = sys.argv[1], sys.argv[2]
    a = dict(v.split('=') for v in spec.split(','))
    q, r = run(int(a['N']), int(a['steps']), a['rule'], float(a.get('band', 1.5)), int(a.get('n', 10)), a.get('kind', 'smooth'), speed=float(a.get('speed', 1.0)), it=int(a.get('it', 14)))
    N = int(a['N']); m = N // 32
    r['q32'] = q.reshape(N, N)[::m, ::m].ravel().tolist()
    print({k: v for k, v in r.items() if k != 'q32'}, flush=True)
    json.dump(r, open(out, 'w'))
