"""2-D model: Stokes energy in stream-function coordinates on a tensor lattice with
thin rows and columns and a block body; two-level additive Schwarz with a coarse
space from one generalized eigenproblem a patch (declared number tau), beside a
fixed coarse space. Reports true extreme eigenvalues against the proved bound."""
import sys, json
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla


def build(hx, hy, dry):
    """Squares matrix S (rows: local squares, columns: free vertices); A = S'S."""
    nx, ny = len(hx), len(hy)
    wet = ~dry
    def cw(i, j):
        return 0 <= i < nx and 0 <= j < ny and wet[i, j]
    nv = (nx + 1) * (ny + 1)
    vid = lambda i, j: i * (ny + 1) + j
    free = np.zeros(nv, bool)
    for i in range(1, nx):
        for j in range(1, ny):
            free[vid(i, j)] = cw(i-1, j-1) and cw(i, j-1) and cw(i-1, j) and cw(i, j)
    # u on vertical faces (i, j+1/2): (psi(i,j+1)-psi(i,j))/hy[j]
    def urow(i, j):
        return {vid(i, j+1): 1.0/hy[j], vid(i, j): -1.0/hy[j]}
    def vrow(i, j):  # horizontal face (i+1/2, j)
        return {vid(i+1, j): -1.0/hx[i], vid(i, j): 1.0/hx[i]}
    def comb(a, ra, b, rb):
        d = {}
        for k, v in ra.items(): d[k] = d.get(k, 0.0) + a*v
        for k, v in rb.items(): d[k] = d.get(k, 0.0) + b*v
        return d
    rows = []
    for i in range(nx):
        for j in range(ny):
            if not wet[i, j]: continue
            w = np.sqrt(hx[i]*hy[j])
            rows.append(comb(w/hx[i], urow(i+1, j), -w/hx[i], urow(i, j)))
            rows.append(comb(w/hy[j], vrow(i, j+1), -w/hy[j], vrow(i, j)))
    for i in range(nx + 1):
        for j in range(ny + 1):
            # du/dy at vertex: faces (i, j+1/2) above and (i, j-1/2) below
            fa = cw(i-1, j) and cw(i, j); fb = cw(i-1, j-1) and cw(i, j-1)
            anya = cw(i-1, j) or cw(i, j); anyb = cw(i-1, j-1) or cw(i, j-1)
            wx = 0.5*((hx[i-1] if i > 0 else 0.0) + (hx[i] if i < nx else 0.0))
            if i in (0, nx): fa = fb = False
            if fa and (fb or anyb):
                d = 0.5*(hy[j] + hy[j-1]); w = np.sqrt(wx*d)
                rows.append(comb(w/d, urow(i, j), -w/d, urow(i, j-1)))
            elif fb and anya:
                d = 0.5*(hy[j] + hy[j-1]); w = np.sqrt(wx*d)
                rows.append(comb(w/d, urow(i, j), -w/d, urow(i, j-1)))
            elif fa:
                d = 0.5*hy[j]; w = np.sqrt(wx*d); rows.append(comb(w/d, urow(i, j), 0.0, {}))
            elif fb:
                d = 0.5*hy[j-1]; w = np.sqrt(wx*d); rows.append(comb(w/d, urow(i, j-1), 0.0, {}))
            # dv/dx at vertex: faces (i+1/2, j) right and (i-1/2, j) left
            fa = cw(i, j-1) and cw(i, j); fb = cw(i-1, j-1) and cw(i-1, j)
            anya = cw(i, j-1) or cw(i, j); anyb = cw(i-1, j-1) or cw(i-1, j)
            wy = 0.5*((hy[j-1] if j > 0 else 0.0) + (hy[j] if j < ny else 0.0))
            if j in (0, ny): fa = fb = False
            if fa and (fb or anyb):
                d = 0.5*(hx[i] + hx[i-1]); w = np.sqrt(wy*d)
                rows.append(comb(w/d, vrow(i, j), -w/d, vrow(i-1, j)))
            elif fb and anya:
                d = 0.5*(hx[i] + hx[i-1]); w = np.sqrt(wy*d)
                rows.append(comb(w/d, vrow(i, j), -w/d, vrow(i-1, j)))
            elif fa:
                d = 0.5*hx[i]; w = np.sqrt(wy*d); rows.append(comb(w/d, vrow(i, j), 0.0, {}))
            elif fb:
                d = 0.5*hx[i-1]; w = np.sqrt(wy*d); rows.append(comb(w/d, vrow(i-1, j), 0.0, {}))
    fidx = -np.ones(nv, int); fidx[free] = np.arange(free.sum())
    R, C, V = [], [], []
    r = 0
    for d in rows:
        ks = [(fidx[k], v) for k, v in d.items() if fidx[k] >= 0 and v != 0.0]
        if not ks: continue
        for c, v in ks: R.append(r); C.append(c); V.append(v)
        r += 1
    S = sp.csr_matrix((V, (R, C)), shape=(r, int(free.sum())))
    ij = np.array([(i, j) for i in range(nx+1) for j in range(ny+1)])[free]
    return S, ij


def patches(ij, hx, hy, Hb, ov, pou='idx'):
    """Patches Hb wide with overlap ov and positive partition weights.
    pou 'idx': blocks and weights by lattice index. 'pos': by position (a hat in x and y)."""
    nx, ny = len(hx), len(hy)
    cm = 2
    while (cm - 1) * Hb - 2 * ov < 2: cm += 1
    out = []
    if pou == 'idx':
        px = ij[:, 0].astype(float); py = ij[:, 1].astype(float); Lx, Ly = nx + 1.0, ny + 1.0
        def ramp(k, a, b):
            return np.minimum(np.minimum(k - (a - ov) + 1, (b - 1 + ov) - k + 1), ov + 1)
    else:
        X = np.concatenate([[0.0], np.cumsum(hx)]); Y = np.concatenate([[0.0], np.cumsum(hy)])
        px = X[ij[:, 0]]; py = Y[ij[:, 1]]; Lx, Ly = X[-1], Y[-1]
        def ramp(k, a, b):
            return np.minimum(np.minimum(k - (a - ov), (b + ov) - k), 2.0 * ov)
    nbx = int(np.ceil(Lx / Hb)); nby = int(np.ceil(Ly / Hb))
    for bi in range(nbx):
        for bj in range(nby):
            wx = ramp(px, bi * Hb, (bi + 1) * Hb); wy = ramp(py, bj * Hb, (bj + 1) * Hb)
            idx = np.nonzero((wx > 0) & (wy > 0))[0]
            if len(idx) == 0: continue
            out.append(dict(idx=idx, w=wx[idx] * wy[idx], col=int((bi % cm) * cm + (bj % cm))))
    tot = np.zeros(len(ij))
    for p in out: tot[p['idx']] += p['w']
    assert (tot > 0).all()
    for p in out: p['D'] = p['w'] / tot[p['idx']]
    return out


def setup(S, ij, pts, tau, mode, strip=None):
    """mode 'spec': eigenvectors with mu < 1/tau; 'fix': D * (1, x, y).
    strip: set of patch numbers whose spectral functions are taken out (control)."""
    n = S.shape[1]
    A = (S.T @ S).toarray()
    Scsc = S.tocsc()
    nsub = np.zeros(S.shape[0], int)
    Z = []; loc = []; nper = []; mus = []; split = []
    for q, p in enumerate(pts):
        idx = p['idx']; D = p['D']
        inn = np.zeros(n, bool); inn[idx] = True
        # squares wholly inside the patch
        cnt_in = (S != 0).astype(int) @ inn.astype(int)
        cnt = np.asarray((S != 0).sum(axis=1)).ravel()
        rows = np.nonzero(cnt_in == cnt)[0]
        nsub[rows] += 1
        Sl = S[rows][:, idx].toarray()
        At = Sl.T @ Sl
        Ai = A[np.ix_(idx, idx)]
        loc.append((idx, sla.cho_factor(Ai)))
        if mode == 'fix':
            x = ij[idx, 0].astype(float); y = ij[idx, 1].astype(float)
            for f in (np.ones(len(idx)), x - x.mean(), y - y.mean()):
                z = np.zeros(n); z[idx] = D * f
                if np.abs(z).max() > 0: Z.append(z)
            nper.append(3); continue
        # (D A_i D) w = theta (At + D A_i D) w, theta in [0, 1); bad = theta > tau / (1 + tau).
        # No division by a weight: a vertex with a tiny weight is harmless.
        DAD = (Ai * D[:, None]) * D[None, :]
        G = At + DAD
        sc = 1.0 / np.sqrt(np.diag(G))
        th, W = sla.eigh(sc[:, None] * DAD * sc[None, :], sc[:, None] * G * sc[None, :])
        th = th[::-1]; W = (sc[:, None] * W)[:, ::-1]          # largest theta first
        th = np.clip(th, 0.0, 1.0 - 1e-16)
        nb = int((th > tau / (1.0 + tau)).sum()) if mode == 'spec' else min(int(tau), len(th))
        bad = np.arange(nb)
        nxt = th[nb] if nb < len(th) else 0.0
        mus.append(float((1.0 - nxt) / nxt) if nxt > 0 else float('inf'))
        Y = (D[:, None] * W[:, :nb]) / np.sqrt(np.maximum(th[:nb], 1e-300))[None, :]   # A_i-orthonormal
        if strip is not None and q in strip:
            bad = bad[:0]
        nper.append(len(bad))
        split.append((idx, D, Y[:, bad], Ai))
        for k in bad:
            z = np.zeros(n); z[idx] = Y[:, k]; Z.append(z)
    Z = np.array(Z).T if Z else np.zeros((n, 0))
    return dict(A=A, Z=Z, loc=loc, nper=nper, k0=int(nsub.max()), uncovered=int((nsub == 0).sum()),
                mus=mus, split=split)


def apply_M(st, r):
    out = np.zeros_like(r)
    for idx, cf in st['loc']:
        out[idx] += sla.cho_solve(cf, r[idx])
    if st['Z'].shape[1]:
        out += st['Z'] @ (st['Epinv'] @ (st['Z'].T @ r))
    return out


def analyse(st, pts, tau, tol=1e-8, seed=0):
    A = st['A']; n = A.shape[0]; Z = st['Z']
    if Z.shape[1]:
        E = Z.T @ A @ Z
        sE = 1.0 / np.sqrt(np.diag(E)); En = sE[:, None] * E * sE[None, :]
        w, Q = np.linalg.eigh(En)
        keep = w > 1e-10 * w.max()
        st['Epinv'] = (sE[:, None] * Q[:, keep]) @ np.diag(1.0 / w[keep]) @ (Q[:, keep].T * sE[None, :])
        st['coarse_rank'] = int(keep.sum())
    else:
        st['coarse_rank'] = 0
    # dense preconditioner and spectrum of M A in the A inner product (scaled)
    s = 1.0 / np.sqrt(np.diag(A)); As = s[:, None] * A * s[None, :]
    Minv = np.zeros((n, n))
    for idx, cf in st['loc']:
        Minv[np.ix_(idx, idx)] += sla.cho_solve(cf, np.eye(len(idx)))
    if Z.shape[1]:
        Minv += Z @ st['Epinv'] @ Z.T
    Ms = Minv / s[:, None] / s[None, :]
    L = np.linalg.cholesky(As)
    ev = np.linalg.eigvalsh(L.T @ Ms @ L)
    # the proof's own splitting, measured: v_i = (1 - Yb Yb' A_i) D_i R_i v, v_0 = the rest
    csplit = cloc = None
    if st['split']:
        Q = np.zeros((n, n)); T0 = np.zeros((n, n))
        for idx, D, Yb, Ai in st['split']:
            Pb = Yb @ (Yb.T @ Ai)
            Ti = (np.eye(len(idx)) - Pb) * D[None, :]
            Q[np.ix_(idx, idx)] += Ti.T @ Ai @ Ti
            T0[np.ix_(idx, idx)] += Pb * D[None, :]
        Li = np.linalg.inv(L)
        def top(Qm):
            Qs = s[:, None] * Qm * s[None, :]
            return float(np.linalg.eigvalsh(Li @ Qs @ Li.T)[-1])
        cloc = top(Q); csplit = top(Q + T0.T @ A @ T0)
    # colours: check same-colour patches do not interact
    ncol = len(set(p['col'] for p in pts)); okcol = True
    nzA = np.abs(A) > 0
    for c in set(p['col'] for p in pts):
        seen = np.zeros(n, int)
        for p in pts:
            if p['col'] == c:
                m = np.zeros(n, bool); m[p['idx']] = True
                reach = nzA[:, m].any(axis=1)
                if (seen[reach] > 0).any(): okcol = False
                seen[m] += 1
    k0 = st['k0']
    if st['mus']: tau = 1.0 / min(st['mus'])   # the number the stored functions certify, at set-up
    C0 = (1 + np.sqrt(ncol * k0 * tau))**2 + k0 * tau
    a = 1.0 / C0; Atop = ncol + 1.0
    kap = Atop / a
    Nb = int(np.ceil(np.arccosh(1 / tol) / np.arccosh((kap + 1) / (kap - 1))))
    # conjugate gradients, energy error against a direct solve
    rng = np.random.default_rng(seed)
    steps = []
    for trial in range(3):
        b = As @ (rng.standard_normal(n))
        xs = np.linalg.solve(As, b); e0 = np.sqrt(xs @ As @ xs)
        x = np.zeros(n); r = b.copy(); z = Ms @ r; p = z.copy(); rz = r @ z; k = 0
        while k < 600:
            e = x - xs
            if np.sqrt(abs(e @ As @ e)) <= tol * e0: break
            Ap = As @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap
            z = Ms @ r; rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2; k += 1
        steps.append(k)
    # hybrid form: coarse part by projection, M_hy = Q + (1 - Q A) M_1 (1 - A Q)
    hy = {}
    if Z.shape[1] and st['split']:
        Qs = (Z @ st['Epinv'] @ Z.T) / s[:, None] / s[None, :]
        M1 = Ms - Qs; IQ = np.eye(n) - Qs @ As
        Mh = Qs + IQ @ M1 @ IQ.T; Mh = 0.5 * (Mh + Mh.T)
        evh = np.linalg.eigvalsh(L.T @ Mh @ L)
        ah = min(1.0, 1.0 / (tau * k0)); Ah = max(1.0, float(ncol)); kh = Ah / ah
        Nh = int(np.ceil(np.arccosh(1 / tol) / np.arccosh((kh + 1) / (kh - 1))))
        b = As @ rng.standard_normal(n); xs = np.linalg.solve(As, b); e0 = np.sqrt(xs @ As @ xs)
        x = np.zeros(n); r = b.copy(); z = Mh @ r; p = z.copy(); rz = r @ z; k = 0
        while k < 600:
            e = x - xs
            if np.sqrt(abs(e @ As @ e)) <= tol * e0: break
            Ap = As @ p; al = rz / (p @ Ap); x += al * p; r -= al * Ap
            z = Mh @ r; rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2; k += 1
        th = 0.5 * (Ah + ah); de = 0.5 * (Ah - ah); sg = th / de
        x = np.zeros(n); r = b.copy(); rho = 1.0 / sg; d = (Mh @ r) / th
        for kk in range(Nh):
            x = x + d; r = r - As @ d
            rho2 = 1.0 / (2 * sg - rho); d = rho2 * rho * d + (2 * rho2 / de) * (Mh @ r); rho = rho2
        e = x - xs
        hy = dict(hy_lmin=float(evh[0]), hy_lmax=float(evh[-1]), hy_a=float(ah), hy_A=float(Ah), hy_N=Nh, hy_cg=k,
                  hy_cheb=float(np.sqrt(abs(e @ As @ e)) / e0))
    cheb = None
    if Nb <= 4000 and np.isfinite(a):
        b = As @ rng.standard_normal(n); xs = np.linalg.solve(As, b); e0 = np.sqrt(xs @ As @ xs)
        th = 0.5 * (Atop + a); de = 0.5 * (Atop - a); sg = th / de
        x = np.zeros(n); r = b.copy(); rho = 1.0 / sg; d = (Ms @ r) / th
        for k in range(Nb):
            x = x + d; r = r - As @ d
            rho2 = 1.0 / (2 * sg - rho); d = rho2 * rho * d + (2 * rho2 / de) * (Ms @ r); rho = rho2
        e = x - xs; cheb = float(np.sqrt(abs(e @ As @ e)) / e0)
    return dict(**hy, csplit=csplit, cloc=cloc, C0sq=float(C0), tau_setup=float(tau), cheb_err=cheb, n=n, coarse=int(Z.shape[1]), coarse_rank=st['coarse_rank'], maxper=int(max(st['nper'])),
                k0=k0, ncol=ncol, okcol=bool(okcol), uncovered=st['uncovered'],
                lmin=float(ev[0]), lmax=float(ev[-1]), a=float(a), Atop=float(Atop), Nbound=Nb,
                cg=steps, condAs=float(np.linalg.cond(As)))


def case(name, n=36):
    """Returns hx, hy, dry."""
    hx = np.ones(n); hy = np.ones(n); dry = np.zeros((n, n), bool)
    k, _, v = name.partition('=')
    v = float(v) if v else 0.0
    if k == 'plain': pass
    elif k == 'strip': hy[0] = v
    elif k == 'shift': hy[0] = 1.0 + v
    elif k == 'film':      # block body 14 wide over a row of height v: a film under it
        hy[0] = v; dry[11:25, 1:13] = True
    elif k == 'filmmid':   # film between body and wall, the thin row only under the body's level
        hy[1] = v; dry[11:25, 2:14] = True
    elif k == 'film2':     # two thin rows (v/2 each) under a body 14 long: a film v thick with unknowns in it
        hy[0] = hy[1] = v / 2; dry[11:25, 2:14] = True
    elif k == 'film2long': # the same under a body 28 long
        hy[0] = hy[1] = v / 2; dry[4:32, 2:14] = True
    elif k == 'film4':     # four thin rows: a film v thick, three unknowns across
        hy[0:4] = v / 4; dry[4:32, 4:16] = True
    elif k == 'mixedmod':  # every fifth row and column thin, 1e-3 to 1e-1
        rng = np.random.default_rng(int(v))
        for q in range(2, n, 5): hx[q] = 10.0**rng.uniform(-3, -1); hy[q] = 10.0**rng.uniform(-3, -1)
        dry[11:25, 3:13] = True
    elif k == 'mixed6':    # the same, 1e-6 to 1e-1
        rng = np.random.default_rng(int(v))
        for q in range(2, n, 5): hx[q] = 10.0**rng.uniform(-6, -1); hy[q] = 10.0**rng.uniform(-6, -1)
        dry[11:25, 3:13] = True
    elif k == 'sliver':    # thin columns beside the body and a thin row over it
        hx[10] = v; hx[25] = v; hy[13] = v; dry[11:25, 3:13] = True
    elif k == 'mixed':     # every fifth row and column thin, sizes spread over decades
        rng = np.random.default_rng(int(v))
        for q in range(2, n, 5): hx[q] = 10.0**rng.uniform(-12, -1); hy[q] = 10.0**rng.uniform(-12, -1)
        dry[11:25, 3:13] = True
    else: raise ValueError(name)
    return hx, hy, dry


def run(name, tau, mode, Hb=6, ov=2, n=36, strip_thin=False, pou='idx'):
    hx, hy, dry = case(name, n)
    S, ij = build(hx, hy, dry)
    pts = patches(ij, hx, hy, Hb, ov, pou)
    strip = None
    if strip_thin:  # control: patches that touch a thin row or column lose their spectral functions
        tx = np.nonzero(hx < 0.5)[0]; ty = np.nonzero(hy < 0.5)[0]
        strip = set()
        for q, p in enumerate(pts):
            I = ij[p['idx']]
            if any(((I[:, 0] == t) | (I[:, 0] == t + 1)).any() for t in tx) or \
               any(((I[:, 1] == t) | (I[:, 1] == t + 1)).any() for t in ty):
                strip.add(q)
    if strip_thin == 2: strip = set(range(len(pts)))   # control 2: every spectral function out
    st = setup(S, ij, pts, tau, mode, strip)
    res = analyse(st, pts, tau)
    res.update(case=name, tau=tau, mode=mode + ('-ctl%d' % strip_thin if strip_thin else ''), Hb=Hb, ov=ov, npatch=len(pts), pou=pou, ncell=n,
               nextmu=min(st['mus']) if st['mus'] else None)
    return res


if __name__ == '__main__':
    out = sys.argv[1]
    specs = sys.argv[2:]
    with open(out, 'a') as f:
        for sp_ in specs:
            name, tau, mode, Hb, ov, ctl, pou, nc = sp_.split(',')
            try:
                r = run(name, float(tau), mode, int(Hb), int(ov), n=int(nc), strip_thin=int(ctl), pou=pou)
            except np.linalg.LinAlgError as e:
                r = dict(case=name, tau=float(tau), mode=mode, Hb=int(Hb), ov=int(ov), pou=pou, ncell=int(nc), refused=str(e)[:60])
            f.write(json.dumps(r) + '\n'); f.flush()
            print(json.dumps(r))
