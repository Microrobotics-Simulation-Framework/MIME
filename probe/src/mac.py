"""2-D test rig for split time rules with a rigid body in a box of fluid.  Own code.
Staggered lattice, N x N cells, box 1 x 1, closed no-slip walls, fluid density 1.
Body: a weight chi in [0,1] a face cell (smooth step of the signed distance, width WID cells).
Space at a pose: face velocity = (fluid value f on the share 1-chi) and (rigid motion R q on the share chi).
Coordinates y = (g, q), g = sqrt(1-chi) f.  Mass: h^2 on g, Mq = h^2 R' chi R + excess mass on q.
Mixture field v = L y = sqrt(1-chi) g + chi R q carries the divergence rows, the viscous form and the transport.
Step: move pose by the old twist; read u (and k) on the new space (projection, cell by cell); transport
(Cayley, skew, carrier the read field) ; one solve (backward Euler, viscosity, divergence rows, rows on q).
rule 0: plain split.  rule 1: transport carries the last solve's change k; the solve starts from ut - k.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, json

WID = 1.0

class Rig:
    def __init__(s, N, nu, shape, a, b, rho):
        s.N = N; s.h = h = 1.0 / N; s.nu = nu; s.shape = shape; s.a = a; s.b = b; s.rho = rho
        s.nu_ = (N - 1) * N; s.nF = 2 * s.nu_
        I, J = np.meshgrid(np.arange(1, N), np.arange(N), indexing="ij")
        s.xu = (I * h).ravel(); s.yu = ((J + 0.5) * h).ravel()
        I, J = np.meshgrid(np.arange(N), np.arange(1, N), indexing="ij")
        s.xv = ((I + 0.5) * h).ravel(); s.yv = (J * h).ravel()
        s.X = np.r_[s.xu, s.xv]; s.Y = np.r_[s.yu, s.yv]
        s.isu = np.r_[np.ones(s.nu_, bool), np.zeros(s.nu_, bool)]
        T1 = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(N - 1, N - 1))
        d = 2 * np.ones(N); d[0] = d[-1] = 3
        T2 = sp.diags([-np.ones(N - 1), d, -np.ones(N - 1)], [-1, 0, 1])
        Ku = sp.kron(T1, sp.eye(N)) + sp.kron(sp.eye(N - 1), T2)
        Kv = sp.kron(T2, sp.eye(N - 1)) + sp.kron(sp.eye(N), T1)
        s.K = sp.block_diag([Ku, Kv]).tocsr()
        # divergence, cells (i,j) -> row i*N+j ; drop the last row (closed box)
        r = []; c = []; v = []
        uid = lambda i, j: (i - 1) * N + j
        vid = lambda i, j: s.nu_ + i * (N - 1) + (j - 1)
        for i in range(N):
            for j in range(N):
                row = i * N + j
                if i + 1 < N: r.append(row); c.append(uid(i + 1, j)); v.append(1.0)
                if i >= 1: r.append(row); c.append(uid(i, j)); v.append(-1.0)
                if j + 1 < N: r.append(row); c.append(vid(i, j + 1)); v.append(1.0)
                if j >= 1: r.append(row); c.append(vid(i, j)); v.append(-1.0)
        s.D = sp.csr_matrix((v, (r, c)), shape=(N * N, s.nF))[:-1]
        ar = np.pi * a * b
        s.Mex = np.diag([(rho - 1) * ar, (rho - 1) * ar, (rho - 1) * ar * (a * a + b * b) / 4])
        # index tables for the transport
        s.UI = np.zeros((N + 1, N), int) - 1; s.UI[1:N, :] = np.arange(s.nu_).reshape(N - 1, N)
        s.VI = np.zeros((N, N + 1), int) - 1; s.VI[:, 1:N] = s.nu_ + np.arange(s.nu_).reshape(N, N - 1)

    def chi(s, pose):
        xc, yc, th = pose
        dx = s.X - xc; dy = s.Y - yc
        if s.shape == "disc":
            sd = np.hypot(dx, dy) - s.a
        else:
            c, sn = np.cos(th), np.sin(th)
            x = c * dx + sn * dy; y = -sn * dx + c * dy
            r = np.sqrt((x / s.a) ** 2 + (y / s.b) ** 2) + 1e-300
            gr = np.sqrt(x * x / s.a ** 4 + y * y / s.b ** 4) / r + 1e-300
            sd = (r - 1) / gr
        t = np.clip(0.5 - sd / (WID * s.h), 0, 1)
        return t * t * (3 - 2 * t)

    def space(s, pose):
        ch = s.chi(pose)
        R = np.zeros((s.nF, 3))
        R[s.isu, 0] = 1; R[s.isu, 2] = -(s.Y[s.isu] - pose[1])
        R[~s.isu, 1] = 1; R[~s.isu, 2] = s.X[~s.isu] - pose[0]
        sq = np.sqrt(1 - ch)
        L = sp.hstack([sp.diags(sq), sp.csr_matrix(ch[:, None] * R)]).tocsr()
        Mq = s.h ** 2 * R.T @ (ch[:, None] * R) + s.Mex
        M = sp.block_diag([s.h ** 2 * sp.eye(s.nF), sp.csr_matrix(Mq)]).tocsr()
        # shear inside a cut cell between its wet share and its body share: nu x 4 chi (f - R q)^2, written in g
        J = sp.hstack([sp.eye(s.nF), sp.csr_matrix(-sq[:, None] * R)]).tocsr()
        Wn = (J.T @ sp.diags(4 * ch) @ J).tocsr()
        return dict(ch=ch, R=R, sq=sq, L=L, Mq=Mq, M=M, pose=pose, Wn=Wn)

    def read(s, y, So, Sn, fill=0):
        """projection of the old function on the new space, cell by cell (shares taken as nested)."""
        g, q = y[:-3], y[-3:]
        co, cn = So["ch"], Sn["ch"]
        ao = 1 - co
        f = np.where(ao > 0, g / np.where(ao > 0, So["sq"], 1), 0.0)
        W = So["R"] @ q
        bq = s.h ** 2 * Sn["R"].T @ (np.minimum(co, cn) * W + np.maximum(cn - co, 0) * f) + s.Mex @ q
        qn = np.linalg.solve(Sn["Mq"], bq)
        born = np.maximum(co - cn, 0)
        B = W
        if fill:
            th = born / np.where(2 * born + ao > 0, 2 * born + ao, 1)
            B = W + th * (f - W)
        an = 1 - cn
        fn = np.where(an > 0, ((1 - np.maximum(co, cn)) * f + born * B) / np.where(an > 0, an, 1), 0.0)
        return np.r_[Sn["sq"] * fn, qn]

    def transport_matrix(s, c):
        N, h = s.N, s.h
        U = np.zeros((N + 1, N)); U[1:N] = c[:s.nu_].reshape(N - 1, N)
        V = np.zeros((N, N + 1)); V[:, 1:N] = c[s.nu_:].reshape(N, N - 1)
        P = []; Q = []; F = []
        def add(p, q, f):
            p = p.ravel(); q = q.ravel(); f = f.ravel(); m = (p >= 0) & (q >= 0)
            P.append(p[m]); Q.append(q[m]); F.append(f[m])
        add(s.UI[:-1, :], s.UI[1:, :], (U[:-1] + U[1:]) / 2)
        add(s.UI[1:N, :-1], s.UI[1:N, 1:], (V[:-1, 1:N] + V[1:, 1:N]) / 2)
        add(s.VI[:, :-1], s.VI[:, 1:], (V[:, :-1] + V[:, 1:]) / 2)
        add(s.VI[:-1, 1:N], s.VI[1:, 1:N], (U[1:N, :-1] + U[1:N, 1:]) / 2)
        P = np.concatenate(P); Q = np.concatenate(Q); F = np.concatenate(F) / (2 * h)
        return sp.csr_matrix((np.r_[F, -F], (np.r_[P, Q], np.r_[Q, P])), shape=(s.nF, s.nF))

    def rowsmat(s, S, rows):
        G = s.D @ S["L"]
        live = np.asarray(abs(s.D) @ (S["ch"] < 1)).ravel() > 0      # cells with all four faces inside the body have an empty row
        G = G[live]
        if len(rows):
            C = sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), s.nF + np.array(rows))), shape=(len(rows), s.nF + 3))
            G = sp.vstack([G, C]).tocsr()
        return G, live

    def solve(s, w, S, dt, rows, vals, nu=None, full=False):
        nu = s.nu if nu is None else nu
        L, M = S["L"], S["M"]
        G, live = s.rowsmat(S, rows)
        H = M / dt + nu * (L.T @ s.K @ L + S["Wn"])
        Z = sp.bmat([[H, G.T], [G, None]]).tocsc()
        rhs = np.r_[M @ w / dt, np.zeros(int(live.sum())), vals]
        z = spl.splu(Z).solve(rhs)
        if not full: return z[:s.nF + 3]
        lam = np.zeros(len(live) + len(rows)); lam[np.r_[live, np.ones(len(rows), bool)]] = z[s.nF + 3:]
        return z[:s.nF + 3], lam

    def kick(s, lam, u, S, dt, rows):
        """the kick re-made on this space: M k = - dt (rows' lam + friction at u)."""
        G, live = s.rowsmat(S, rows)
        f = G.T @ lam[np.r_[live, np.ones(len(rows), bool)]] + s.nu * ((S["L"].T @ (s.K @ (S["L"] @ u))) + S["Wn"] @ u)
        return -dt * spl.spsolve(S["M"].tocsc(), f)

def run(case, rule, spt, turns, N=24, nu=4.5e-4, rho=10.0, drive=0.0, fill=0, kstart=1, log=None, x0=0.5, y0=0.5, order=0, release=-1):
    shape = "disc" if "disc" in case else "ell"
    a, b = (0.15, 0.15) if shape == "disc" else (0.2, 0.12)
    rg = Rig(N, nu, shape, a, b, rho)
    held = "held" in case; driven = "driven" in case; turn = "turn" in case
    rows = []; vals = []
    if held: rows, vals = [0, 1], [0.0, 0.0]
    if driven: rows, vals = [0, 1], [drive, 0.0]
    if turn: rows, vals = rows + [2], vals + [1.0]
    dt = 2 * np.pi / spt
    pose = np.array([x0, y0, 0.0])
    S = rg.space(pose)
    y = np.zeros(rg.nF + 3); y[-1] = 1.0
    if driven: y[-3] = drive
    u = rg.solve(y, S, dt, rows, vals, nu=0.0)          # first field: projection only
    E = lambda S, y: 0.5 * y @ (S["M"] @ y)
    sp0 = u[-1]; E0 = E(S, u)
    k = np.zeros_like(u)
    lam = [np.zeros(rg.D.shape[0] + len(rows))]
    def trans(u, k, Sn, d):
        L, M = Sn["L"], Sn["M"]
        Nm = rg.h ** 2 * (L.T @ rg.transport_matrix(L @ u) @ L)
        e = E(Sn, u)
        rhs = (M - dt / 2 * Nm) @ u + (M @ k if rule else 0)
        ut = spl.splu((M + dt / 2 * Nm).tocsc()).solve(rhs)
        d["tr"] = E(Sn, ut) - e
        d["Au2"] = float((Nm @ u) @ spl.spsolve(M.tocsc(), Nm @ u)) * dt * dt / 2
        return ut
    def step(u, k, S, move=True):
        d = {}
        if order == 1:      # transport on the old space first, then move and read (rules 0, 1 only)
            d["kin"] = float(k @ (S["M"] @ k)) / 4
            ut = trans(u, k, S, d)
            twist = u[-3:]
        if move:
            pn = pose_next(S["pose"], u[-3:], dt); Sn = rg.space(pn)
            d["nb"] = int(np.sum((S["ch"] >= 1) & (Sn["ch"] < 1))); d["nd"] = int(np.sum((S["ch"] < 1) & (Sn["ch"] >= 1)))
            if order == 1:
                e = E(S, ut); ut = rg.read(ut, S, Sn, fill); k = rg.read(k, S, Sn, fill) if rule == 1 else k
                d["read"] = E(Sn, ut) - e
            else:
                e = E(S, u); u = rg.read(u, S, Sn, fill); k = rg.read(k, S, Sn, fill) if rule == 1 else k
                if rule == 3: u = rg.solve(u, Sn, dt, rows, vals, nu=0.0)
                d["read"] = E(Sn, u) - e
        else:
            Sn = S; d["read"] = 0.0; d["nb"] = d["nd"] = 0
        if order == 0:
            if rule >= 2: k = rg.kick(lam[0], u, Sn, dt, rows)
            d["kin"] = float(k @ (Sn["M"] @ k)) / 4
            ut = trans(u, k, Sn, d)
        L, M = Sn["L"], Sn["M"]
        w = ut - k if rule else ut
        u1, lam[0] = rg.solve(w, Sn, dt, rows, vals, full=True)
        v = L @ u1
        d["visc"] = dt * rg.nu * float(v @ (rg.K @ v) + u1 @ (Sn["Wn"] @ u1))
        d["sol"] = E(Sn, u1) - E(Sn, ut)
        k1 = u1 - w
        d["k2"] = float(k1 @ (M @ k1)) / 4
        return u1, k1, Sn, d
    if rule and kstart:
        uu, kk = u, k
        for i in range(2): uu, kk, _, _ = step(uu, kk, S, move=False)
        k = kk          # rules 2, 3 keep lam
    bign = 0.0; nst = int(round(spt * turns)); ups = 0; upn = 0; bigup = 0.0; upsv = 0; bigv = 0.0
    tot = dict(read=0.0, tr=0.0, sol=0.0, visc=0.0, Au2=0.0, nb=0, nd=0)
    Eo = E(S, u); En = Eo + (float(k @ (S["M"] @ k)) / 4 if rule else 0)
    hist = []
    for n in range(nst):
        if n == release:        # the rows on the twist die: the body is let go
            lam[0] = lam[0][:len(lam[0]) - len(rows)]; rows.clear(); vals.clear()
        u, k, S, d = step(u, k, S)
        e = E(S, u); en = e + (d["k2"] if rule else 0)
        if rule: En = Eo + d["kin"]
        work = driven or turn
        if not work:
            if e > Eo * (1 + 1e-12): ups += 1; bigup = max(bigup, (e - Eo) / E0)
            if en > En * (1 + 1e-12) + 1e-13 * E0: upn += 1; bign = max(bign, (en - En) / E0)
            if e + d["visc"] > Eo * (1 + 1e-12): upsv += 1; bigv = max(bigv, (e + d["visc"] - Eo) / E0)
        Eo, En = e, en
        for kx in tot: tot[kx] += d[kx]
        hist.append((u[-1], u[-3], u[-2], S["pose"][0], S["pose"][1], e, d["nb"]))
        if n == release: rel = (e - hist[-2][5]) / E0; relv = (e + d["visc"] - hist[-2][5]) / E0; rell = d["Au2"] / E0
        if not np.isfinite(e) or e > 100 * E0: break
    H = np.array(hist)
    if release < 0: rel = relv = rell = 0.0
    out = dict(case=case, rule=rule, spt=spt, turns=turns, N=N, nu=nu, rho=rho, drive=drive, fill=fill, order=order, rel=rel, relv=relv, rell=rell, steps=len(hist),
               spin0=sp0, spin=H[-1, 0], E0=E0, E=H[-1, 5], ups=ups, upn=upn, bigup=bigup, bign=bign, ups_visc_back=upsv, bigv=bigv,
               x=H[-1, 3], y=H[-1, 4], ux=H[-1, 1], uy=H[-1, 2], births=tot["nb"], deaths=tot["nd"],
               read=tot["read"] / E0, tr=tot["tr"] / E0, sol=tot["sol"] / E0, visc=tot["visc"] / E0, law=tot["Au2"] / E0)
    # birth spike: 5th largest and largest second difference of the spin x steps a turn
    if len(H) > 10:
        d2 = np.abs(np.diff(H[:, 0], 2)) * spt; d2s = np.sort(d2)
        out["d2_5"] = d2s[-5]; out["d2_max"] = d2s[-1]; out["d2_med"] = float(np.median(d2))
    for q in (1, 2, 5):
        i = int(round(spt * q)) - 1
        if i < len(H): out[f"spin{q}"] = H[i, 0]; out[f"x{q}"] = H[i, 3]; out[f"y{q}"] = H[i, 4]
    if log: np.save(log, H)
    return out

def pose_next(p, q, dt):
    return np.array([p[0] + dt * q[0], p[1] + dt * q[1], p[2] + dt * q[2]])

if __name__ == "__main__":
    kw = {}
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = v if k == "case" or k == "log" else (int(v) if k in ("rule", "spt", "N", "fill", "kstart", "order", "release") else float(v))
    print(json.dumps(run(**kw)))
