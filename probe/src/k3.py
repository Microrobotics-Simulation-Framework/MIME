"""3-D kinematics: a volume-keeping carry map from a blended vector potential, as three planar
midpoint steps (one for each component of the potential). No flow is solved.
Scene: a sphere of radius 1 at gap g from a plane wall, sliding along it, inside a far box."""
import sys, json
import numpy as np

def f(s):
    return s * s * (3 - 2 * s)

def pos(d):
    return np.where(d.real > 0, d, 0 * d)

class Scene:
    def __init__(s, g, tilt, U, om, gauge=(0, 0, 0)):
        s.n = np.array([np.sin(tilt), np.cos(tilt), 0.0])       # wall normal; wall through 0
        s.c = (1 + g) * s.n; s.R = 1.0
        s.U, s.om, s.a = np.array(U, float), np.array(om, float), np.array(gauge, float)
        s.walls = [(s.n * 0, s.n)]
        for k in range(3):
            for sg in (-1, 1):
                e = np.zeros(3); e[k] = -sg
                s.walls.append((-9 * e, e))
        s.walls = [(p, n) for p, n in s.walls if not (abs(n @ s.n) > 0.99 and n @ s.n > 0 and p @ p > 0)]
    def chi(s, x, cm):
        X = [x[..., i] - cm[i] for i in range(3)]
        d0 = pos(np.sqrt(X[0] ** 2 + X[1] ** 2 + X[2] ** 2) - s.R)
        ch = 1.0
        for p, n in s.walls:
            dj = pos(sum((x[..., i] - p[i]) * n[i] for i in range(3)))
            ch = ch * f(dj / (d0 + dj + 1e-300))
        return ch, X
    def H(s, x, k, cm):
        ch, X = s.chi(x, cm)
        p, q = (k + 1) % 3, (k + 2) % 3
        Ak = 0.5 * (s.U[p] * X[q] - s.U[q] * X[p]) - 0.5 * (X[0] ** 2 + X[1] ** 2 + X[2] ** 2 - s.R ** 2) * s.om[k] + s.a[k]
        return ch * Ak
    def v(s, x, k, cm):
        p, q = (k + 1) % 3, (k + 2) % 3
        e = 1e-30
        ep = np.zeros(3, complex); ep[p] = 1j * e
        eq = np.zeros(3, complex); eq[q] = 1j * e
        out = np.zeros(x.shape)
        out[..., p] = s.H(x + eq, k, cm).imag / e
        out[..., q] = -s.H(x + ep, k, cm).imag / e
        return out
    def Dv(s, x, k, cm, de):
        p, q = (k + 1) % 3, (k + 2) % 3
        J = np.zeros(x.shape[:-1] + (2, 2))
        for jj, ax in enumerate((p, q)):
            e = np.zeros(3); e[ax] = de
            d = (s.v(x + e, k, cm) - s.v(x - e, k, cm)) / (2 * de)
            J[..., 0, jj], J[..., 1, jj] = d[..., p], d[..., q]
        return J
    def sub(s, x, k, c0, dt, de, it=40):
        """planar midpoint step k from centre c0; returns y, new centre, residual, least 1 + (dt/2)^2 det"""
        p, q = (k + 1) % 3, (k + 2) % 3
        dc = np.zeros(3); dc[p], dc[q] = 0.5 * s.U[p] * dt, 0.5 * s.U[q] * dt
        cm = c0 + dc / 2; a = dt / 2
        m = x + a * s.v(x, k, cm)
        for i in range(it):
            F = (m - x - a * s.v(m, k, cm))[..., [p, q]]
            J = np.eye(2) - a * s.Dv(m, k, cm, de)
            d = np.linalg.solve(J, F[..., None])[..., 0]
            m[..., p] -= d[..., 0]; m[..., q] -= d[..., 1]
        F = m - x - a * s.v(m, k, cm)
        A = s.Dv(m, k, cm, de)
        D = 1 + a * a * np.linalg.det(A)
        return 2 * m - x, c0 + dc, np.abs(F).max(), D.min()
    def step(s, x, dt, de):
        c = s.c.copy(); res = 0; Dm = 9; gaps = []
        for k in range(3):
            x, c, r, D = s.sub(x, k, c, dt, de)
            res = max(res, r); Dm = min(Dm, D); gaps.append(float(c @ s.n - s.R))
        return x, c, res, Dm, gaps
    def body(s, x, dt):
        c = s.c.copy()
        for k in range(3):
            p, q = (k + 1) % 3, (k + 2) % 3
            dc = np.zeros(3); dc[p], dc[q] = 0.5 * s.U[p] * dt, 0.5 * s.U[q] * dt
            th = 2 * np.arctan(s.om[k] * dt / 2)
            Q = np.eye(3); Q[p, p] = Q[q, q] = np.cos(th); Q[p, q] = -np.sin(th); Q[q, p] = np.sin(th)
            x = c + dc + (x - c) @ Q.T; c = c + dc
        return x

def cloud(S, g, rng, n):
    x = S.c + rng.uniform(-1.6, 1.6, (n, 3))
    r = np.linalg.norm(x - S.c, axis=-1) - S.R
    return x[(r > 0.02 * g) & (x @ S.n > 0.02 * g)]

def check(g, tilt, s, rng, om=(0.3, 0.2, 0.5)):
    t = np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    S = Scene(g, tilt, t, om); dt = s * g; de = 1e-5 * g
    x = cloud(S, g, rng, 3000)
    y, c, res, Dm, gaps = S.step(x.copy(), dt, de)
    h = 1e-4 * g; G = np.zeros((len(x), 3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        G[:, :, j] = (S.step(x + e, dt, de)[0] - S.step(x - e, dt, de)[0]) / (2 * h)
    vol = np.abs(np.linalg.det(G) - 1)
    # control: plain lift with the whole field
    w = sum(S.v(x, k, S.c) for k in range(3))
    Gl = np.zeros((len(x), 3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        Gl[:, :, j] = (x + e + dt * sum(S.v(x + e, k, S.c) for k in range(3)) - (x - e + dt * sum(S.v(x - e, k, S.c) for k in range(3)))) / (2 * h)
    u = rng.normal(size=(400, 3)); xf = S.c + u / np.linalg.norm(u, axis=-1)[:, None]
    yf = S.step(xf.copy(), dt, de)[0]
    xw = rng.uniform(-3, 3, (200, 3)); xw -= np.outer(xw @ S.n, S.n)
    yw = S.step(xw.copy(), dt, de)[0]
    return dict(g=g, tilt=tilt, s=s, n=len(x), res=float(res), vol_med=float(np.median(vol)), vol_max=float(vol.max()), lift=float(np.abs(np.linalg.det(Gl) - 1).max()),
                land=float(np.abs(yf - S.body(xf, dt)).max()), wall=float(np.abs(yw - xw).max()), Dmin=float(Dm), subgaps=[v / g for v in gaps],
                div=float(np.abs(Gl[:, 0, 0] + Gl[:, 1, 1] + Gl[:, 2, 2] - 3).max() / dt / np.abs(Gl - np.eye(3)).max() * dt))

def limit(g, tilt, rng, gauge=(0, 0, 0)):
    t = np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    S = Scene(g, tilt, t, (0, 0, 0), gauge)
    last = None
    for s in np.geomspace(0.01, 16, 43):
        dt = s * g; c = S.c.copy(); Dm = 9; gaps = []
        for k in range(3):
            p, q = (k + 1) % 3, (k + 2) % 3
            dc = np.zeros(3); dc[p], dc[q] = 0.5 * S.U[p] * dt, 0.5 * S.U[q] * dt
            cm = c + dc / 2
            gm = cm @ S.n - S.R
            if gm <= 0:
                return dict(g=g, tilt=tilt, gauge=list(gauge), s=float(s), why='a sub-pose is in the wall', sub=k, last=last)
            x = cm + rng.uniform(-1.4, 1.4, (60000, 3))
            r = np.linalg.norm(x - cm, axis=-1) - S.R; dwl = x @ S.n
            ok = (r > 0) & (dwl > 0)
            x = x[ok]; near = (r[ok] < 4 * gm) & (dwl[ok] < 4 * gm) | (rng.uniform(size=len(x)) < 0.1)
            x = x[near]
            A = S.Dv(x, k, cm, 1e-5 * g)
            D = 1 + (dt / 2) ** 2 * np.linalg.det(A)
            Dm = min(Dm, float(D.min())); c = c + dc
            if Dm <= 0:
                return dict(g=g, tilt=tilt, gauge=list(gauge), s=float(s), why='midpoint rule singular', sub=k, D=Dm, last=last)
        last = (float(s), Dm)
    return dict(g=g, tilt=tilt, gauge=list(gauge), s=None, why='none to 16 gaps', last=last)

if __name__ == '__main__':
    what, out = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(3); res = []
    if what == 'check':
        for g in (0.3, 0.1):
            for tilt in (0.0, np.pi / 4, 0.3):
                for s in (0.05, 0.2):
                    r = check(g, tilt, s, rng); res.append(r); print(r, flush=True)
    if what == 'limit':
        for g in (0.3, 0.1, 0.03):
            for tilt in (0.0, np.pi / 4, 0.3, -np.pi / 4):
                for gauge in ((0, 0, 0), (0, 0, 0.5)):
                    r = limit(g, tilt, rng, gauge); res.append(r); print(r, flush=True)
    json.dump(res, open(out, 'w'))
