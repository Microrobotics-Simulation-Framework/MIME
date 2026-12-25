"""The same bracket for one implicit step from rest with a mass term sigma = density / dt (viscosity 1):
F = min over divergence-free v with the wall values of  int 2 |D v|^2 + sigma |v|^2   (upper: any such v)
F >= Phi(S)^2 / ( int |dev S|^2 + (1 / sigma) int |div S|^2 )  for ANY matrix field S with square-integrable row divergence,
Phi(S) = flux of S's first row through the lid, computed as int S1 . grad(e) + e div S1 with e = y / g (1 on the lid, 0 on the wall).
S: four continuous biquadratic fields, no wall condition.  Own code, a test model."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sla, brk
PER = brk.PER


def upper(geo, Q, sigma, wform='cube'):
    A, Fc, F0 = brk.upper_rows(geo, Q, 1.0, wform)
    n, hx, hy, ncy = Q['n'], Q['hx'], Q['hy'], Q['ncy']
    w0, w1, q, w, inv = brk.weights(geo, Q); qq = q[0]; z = 0 * qq
    Bq = brk.jfun(3 * qq ** 2 - 2 * qq ** 3, 6 * qq - 6 * qq ** 2, 6 - 12 * qq, q)
    yc = (Q['y'], z, 1 + z, z, z, z); sw = np.sqrt(Q['w'] * sigma)
    def rows(j): return np.concatenate([j[2] * sw, -j[1] * sw])
    G0 = rows(brk.jmul(Bq, yc)); Gc = rows(Bq)
    W2 = brk.jmul(w, w)
    if wform == 'cube': W2 = brk.jmul(W2, inv)
    Nx, Nx1, Nx2 = brk.bspl(Q['tx'], hx); Ny, Ny1, Ny2 = brk.bspl(Q['ty'], hy)
    nq = len(qq); nys = ncy + 2; R = []; C = []; V = []; idx = np.arange(nq)
    for a in range(3):
        for b in range(3):
            s = (Nx[a] * Ny[b], Nx1[a] * Ny[b], Nx[a] * Ny1[b], Nx2[a] * Ny[b], Nx1[a] * Ny1[b], Nx[a] * Ny2[b])
            col = ((Q['kx'] + a) % n) * nys + Q['jy'] + b
            R.append(np.concatenate([idx, idx + nq])); C.append(np.concatenate([col, col])); V.append(rows(brk.jmul(W2, s)))
    B = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * nq, A.shape[1]))
    return sp.vstack([A, B]).tocsr(), np.concatenate([Fc, Gc]), np.concatenate([F0, G0])


def lower(geo, Q, sigma):
    """rows of M s: dev S (3 rows a point), div S / sqrt(sigma) (2 rows a point); b: the flux functional."""
    n, hx, hy, ncy = Q['n'], Q['hx'], Q['hy'], Q['ncy']
    sw = np.sqrt(Q['w']); nq = len(sw); nyn = 2 * ncy + 1; nf = 2 * n * nyn
    Nx, Nx1 = brk.lagr(Q['tx'], hx); Ny, Ny1 = brk.lagr(Q['ty'], hy)
    g, g1, g2 = geo.g(Q['x']); e = Q['y'] / g; ex = -Q['y'] * g1 / g ** 2; ey = 1 / g
    R = []; C = []; V = []; idx = np.arange(nq); r2 = np.sqrt(0.5); si = 1 / np.sqrt(sigma)
    b = np.zeros(4 * nf)
    for a in range(3):
        for c in range(3):
            f = Nx[a] * Ny[c]; fx = Nx1[a] * Ny[c]; fy = Nx[a] * Ny1[c]
            col = ((2 * Q['kx'] + a) % (2 * n)) * nyn + 2 * Q['jy'] + c
            # fields: 0 S11, 1 S12, 2 S21, 3 S22
            R += [idx, idx + 3 * nq]; C += [col, col]; V += [f * r2 * sw, fx * si * sw]                       # S11: dev, div row 1
            R += [idx + nq, idx + 3 * nq]; C += [col + nf, col + nf]; V += [f * sw, fy * si * sw]               # S12
            R += [idx + 2 * nq, idx + 4 * nq]; C += [col + 2 * nf, col + 2 * nf]; V += [f * sw, fx * si * sw]   # S21
            R += [idx, idx + 4 * nq]; C += [col + 3 * nf, col + 3 * nf]; V += [-f * r2 * sw, fy * si * sw]      # S22
            np.add.at(b, col, Q['w'] * (f * ex + e * fx)); np.add.at(b, col + nf, Q['w'] * (f * ey + e * fy))
    M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(5 * nq, 4 * nf))
    return M, b


def solve_lower(M, b):
    if M.shape[1] > 3500:
        import scipy.sparse.linalg as spl
        K = (M.T @ M).tocsc(); dg = K.diagonal(); dg[dg <= 0] = dg.max()
        lu = spl.splu((K + sp.diags(1e-10 * dg)).tocsc()); s = lu.solve(b)
        for _ in range(3): s = s + lu.solve(b - K @ s)
        return s
    K = (M.T @ M).toarray(); d = np.sqrt(np.diag(K)); d[d <= 0] = 1.0
    lam, Vv = sla.eigh(K / d[:, None] / d[None, :]); best = None
    for cut in (1e-15, 1e-13, 1e-11, 1e-9):
        keep = lam > cut * lam[-1]; s = (Vv[:, keep] @ ((Vv[:, keep].T @ (b / d)) / lam[keep])) / d
        val = (b @ s) ** 2 / ((M @ s) ** 2).sum()
        if best is None or val > best[1]: best = (s, val)
    return best[0]


def bracket(geo, n, sigma, hy=None, y0=0.0, wform='cube', sides='UL'):
    hx = PER / n; hy = hx if hy is None else hy; nsub = int(max(4, np.ceil(16 * geo.m / n)))
    Q = brk.quad(geo, n, hy, y0, nsub, 4, 6); Qc = brk.quad(geo, n, hy, y0, 4 * nsub, 6, 10); out = dict(n=n, sigma=sigma)
    if 'U' in sides:
        A, Fc, f0 = upper(geo, Q, sigma, wform); u, val = brk.lsq(A, Fc, f0); out['U'] = val
        out['Uc'] = brk.value(*upper(geo, Qc, sigma, wform), u)
    if 'L' in sides:
        M, b = lower(geo, Q, sigma); s = solve_lower(M, b); out['L'] = float((b @ s) ** 2 / ((M @ s) ** 2).sum())
        Mc, bc = lower(geo, Qc, sigma); out['Lc'] = float((bc @ s) ** 2 / ((Mc @ s) ** 2).sum())
    return out
