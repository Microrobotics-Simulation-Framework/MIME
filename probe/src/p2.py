"""The hand-over alone, with integration points instead of exact cuts (no flow, no body faces).
Periodic box of N x N bilinear cells. A lattice field is carried by the volume-keeping map of k2
(band share about a disc that moves and turns) and projected on the same lattice.
 A: Gauss points on the NEW cells, old field read at their feet.
 B: Gauss points of the OLD cells pushed forward (the old measure).
For each: the largest factor by which ANY lattice field's energy can change (top eigenvalue of
T' M T against M) and the momentum defect (column sums)."""
import sys, json
import numpy as np, scipy.sparse as sp, scipy.linalg as la
import k2

class Scene(list):
    band = 0.0

def interp(x, N, h):
    """sparse matrix of the periodic bilinear functions at points x"""
    s = x / h; i = np.floor(s).astype(int); t = s - i
    rows, cols, vals = [], [], []
    r = np.arange(len(x))
    for a in (0, 1):
        for b in (0, 1):
            wa = t[:, 0] if a else 1 - t[:, 0]
            wb = t[:, 1] if b else 1 - t[:, 1]
            rows.append(r); cols.append(((i[:, 0] + a) % N) * N + (i[:, 1] + b) % N); vals.append(wa * wb)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(x), N * N))

def gauss(N, h, n):
    g, w = np.polynomial.legendre.leggauss(n)
    g = (g + 1) / 2 * h; w = w / 2 * h
    c = np.arange(N) * h
    X = (c[:, None] + g[None, :]).ravel(); W = np.tile(w, N)
    P = np.stack(np.meshgrid(X, X, indexing='ij'), -1).reshape(-1, 2)
    return P, np.outer(W, W).ravel()

def run(N, travel, n, band, L=8.0, om=0.5):
    h = L / N
    U = np.array([1.0, 0.3]); U /= np.linalg.norm(U)
    dt = travel * h
    B = Scene([k2.Disc((3.9, 4.1), 1.0, U, om)]); B.band = band
    B[0].mid(dt); de = 1e-5
    y2, w2 = gauss(N, h, 2); P2 = interp(y2, N, h)
    M = (P2.T @ sp.diags(w2) @ P2).toarray()
    pts, wq = gauss(N, h, n)
    out = dict(N=N, travel=travel, n=n, band=band)
    for tag, sgn in (('A', -1), ('B', 1)):
        z, res, det = k2.solve(B, pts, sgn * dt, de, it=40)
        if tag == 'A':      # points on new cells, feet z in the old field
            C = (interp(pts, N, h).T @ sp.diags(wq) @ interp(z % L, N, h)).toarray()
        else:               # old points pushed to z
            C = (interp(z % L, N, h).T @ sp.diags(wq) @ interp(pts, N, h)).toarray()
        T = np.linalg.solve(M, C)
        ev = la.eigh(T.T @ M @ T, M, eigvals_only=True)
        one = np.ones(N * N)
        a = np.sin(2 * np.pi * (np.arange(N)[:, None] * 1 + np.arange(N)[None, :] * 2) / N).ravel() + 0.5
        out[tag] = dict(res=float(res.max()), worst=float(ev[-1] - 1), n_up=int((ev > 1 + 1e-12).sum()),
                        mom_worst=float(np.abs(one @ C - one @ M).max() / h ** 2),
                        smooth_dE=float((T @ a) @ M @ (T @ a) / (a @ M @ a) - 1),
                        smooth_dP=float((one @ M @ (T @ a) - one @ M @ a) / (one @ M @ a)))
    return out

if __name__ == '__main__':
    out = sys.argv[2]; res = []
    Ns = [int(v) for v in sys.argv[1].split(',')]
    for N in Ns:
        for travel in (0.05, 0.2, 0.5, 2.0):
            for n in (2, 3, 4, 6, 10, 16):
                for band in ((1.5,) if n != 4 else (1.5, 0.75, 3.0)):
                    r = run(N, travel, n, band); res.append(r); print(r, flush=True)
    json.dump(res, open(out, 'w'))
