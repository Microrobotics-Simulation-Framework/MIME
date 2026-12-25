"""Motion: a disc (a = 0.45) in a square box (half-width 1) moves at unit speed along x through the lattice.
Backward Euler, energy = strain part + alpha^2 |grad psi - grad psi_old|^2, alpha^2 = 1 / (nu dt). The old field is the
previous step's stream function on its own geometry; inside the old body it is the body's rigid field (option: zero = planted).
Force = derivative of the least energy with respect to the twist. One JSON line a step."""
import sys, json, argparse, numpy as np, scipy.sparse as sp, scipy.linalg as sla
from zc import *


def geo_at(cx, cy, a=0.45, L=1.0, pair=0.0):
    walls = [Line(-L, 0, 1, 0), Line(L, 0, -1, 0), Line(0, -L, 0, 1), Line(0, L, 0, -1)]
    if pair > 0:        # a second, fixed disc (a = 0.3) above the path; the moving disc has a = 0.3; least gap = pair
        return Geo(walls + [Disc(cx, cy, 0.3, 1), Disc(0.0, cy + 0.6 + pair, 0.3, 2)], (-L, L, -L, L),
                   {1: (cx, cy), 2: (0.0, cy + 0.6 + pair)})
    return Geo(walls + [Disc(cx, cy, a, 1)], (-L, L, -L, L), {1: (cx, cy)})


def step(m, old, U, planted, thr=0.0, chunk=40000):
    """m: new Model (alpha set). old: None or (old model, old full vector z, old U). Returns F, z, n_active."""
    nt = m.nphi + 4 * m.nb
    Q = sp.csr_matrix((nt, nt)); b = np.zeros(nt); dd = 0.0
    for a in range(0, len(m.X), chunk):
        X, Y, Wq = m.X[a:a + chunk], m.Y[a:a + chunk], m.Wt[a:a + chunk]
        G = m.rows(X, Y, Wq); n = len(X)
        d = np.zeros(4 * n)
        if old is not None:
            mo, zo, Uo = old
            _, ok = mo.geo.Wval(X, Y)
            Xs = np.where(ok, X, mo.geo.bbox[0] + 0.011); Ys = np.where(ok, Y, mo.geo.bbox[2] + 0.011)   # dummy wet point
            Go = mo.rows(Xs, Ys, Wq)
            do = Go @ zo
            sq = np.sqrt(Wq)
            rig_x = -Uo[1] * m.alpha * sq; rig_y = Uo[0] * m.alpha * sq      # grad psi of a rigid translation
            if planted:
                rig_x = 0 * rig_x; rig_y = 0 * rig_y
            d[2 * n:3 * n] = np.where(ok, do[2 * n:3 * n], rig_x); d[3 * n:] = np.where(ok, do[3 * n:], rig_y)
        Q = Q + G.T @ G; b += G.T @ d; dd += d @ d
    Q = Q.tocsr(); nf = m.nphi + m.nb
    dg = Q.diagonal()[:nf]; act = np.where(dg > thr * dg[:m.nphi].max())[0]   # thr > 0: planted existence threshold
    Qff = Q[act][:, act].toarray(); Qfp = Q[act][:, nf:].toarray(); Qpp = Q[nf:][:, nf:].toarray()
    sc = 1.0 / np.sqrt(np.diag(Qff)); A = Qff * sc[:, None] * sc[None, :]
    rhs = (b[act] - Qfp @ U) * sc
    try:
        zf = sla.cho_solve(sla.cho_factor(A), rhs) * sc
    except sla.LinAlgError:
        ev, V = sla.eigh(A); k = ev > 1e-13 * ev[-1]
        zf = (V[:, k] @ ((V[:, k].T @ rhs) / ev[k])) * sc
    z = np.zeros(nt); z[act] = zf; z[nf:] = U
    F = Qfp.T @ zf + Qpp @ U - b[nf:]
    return F, z, int(len(act))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ninv", type=int, default=8); ap.add_argument("--sub", type=int, default=8, help="steps a cell")
    ap.add_argument("--cells", type=float, default=1.5); ap.add_argument("--nu", type=float, default=1.0)
    ap.add_argument("--x0", type=float, default=0.0); ap.add_argument("--y0", type=float, default=0.0)
    ap.add_argument("--cy", type=float, default=0.021); ap.add_argument("--planted", action="store_true")
    ap.add_argument("--start", type=float, default=-0.30137); ap.add_argument("--thr", type=float, default=0.0)
    ap.add_argument("--pair", type=float, default=0.0); ap.add_argument("--kind", default="herm"); ap.add_argument("--out")
    a = ap.parse_args()
    h = 1.0 / a.ninv; dt = h / a.sub; alpha = np.sqrt(1.0 / (a.nu * dt)); U = np.array([1.0, 0.0, 0.0] + ([0.0, 0.0, 0.0] if a.pair > 0 else []))
    f = open(a.out, "w") if a.out else sys.stdout
    old = None
    nst = int(round(a.cells * a.sub))
    # warm-up: a length 0.2 of steps before the record begins (start from rest)
    for n in range(-int(np.ceil(0.2 / dt)), nst + 1):
        cx = a.start + n * dt
        m = Model(geo_at(cx, a.cy, pair=a.pair), h, x0=a.x0, y0=a.y0, alpha=alpha, ng=6, kind=a.kind)
        F, z, nact = step(m, old, U, a.planted, a.thr)
        old = (m, z, U)
        f.write(json.dumps({"n": n, "t": n * dt, "cx": cx, "dt": dt, "alpha": alpha, "nact": nact, "Fx": float(F[0]), "Fy": float(F[1]),
                            "Fw": float(F[2])}) + "\n"); f.flush()
