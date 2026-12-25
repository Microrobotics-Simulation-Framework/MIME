"""2-D kinematics of a volume-keeping carry map built from a blended stream function.
No flow is solved. Map: y - x = dt * w((x+y)/2), w = curl(psi),
psi = sum_i share_i * (psi_i + c_i), share_i = prod_{j != i} f(d_j / (d_i + d_j)).
Gradient by complex step, Hessian by central differences of that gradient."""
import sys, json
import numpy as np

def f(s):
    return s * s * (3 - 2 * s)

def pos(d):
    return np.where(d.real > 0, d, 0 * d)

class Disc:
    def __init__(s, c, R, U=(0, 0), om=0.0, cc=0.0):
        s.c, s.R, s.U, s.om, s.cc = np.array(c, float), R, np.array(U, float), om, cc
    def mid(s, dt):
        s.cm = s.c + dt * s.U / 2
    def dist(s, x):
        return np.sqrt((x[..., 0] - s.cm[0]) ** 2 + (x[..., 1] - s.cm[1]) ** 2) - s.R
    def psi(s, x):
        X, Y = x[..., 0] - s.cm[0], x[..., 1] - s.cm[1]
        return s.U[0] * Y - s.U[1] * X - s.om * (X * X + Y * Y - s.R ** 2) / 2 + s.cc
    def step(s, x, dt):
        th = 2 * np.arctan(s.om * dt / 2)
        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return s.c + dt * s.U + (x - s.c) @ Q.T
    def face(s, n):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return s.c + s.R * np.stack([np.cos(t), np.sin(t)], -1)

class Rod(Disc):
    """capsule: segment of half length L about c at angle th, radius R"""
    def __init__(s, c, L, R, th, U=(0, 0), om=0.0, cc=0.0):
        Disc.__init__(s, c, R, U, om, cc); s.L, s.th = L, th
    def mid(s, dt):
        s.cm = s.c + dt * s.U / 2; s.thm = s.th + np.arctan(s.om * dt / 2)
    def dist(s, x):
        e = np.array([np.cos(s.thm), np.sin(s.thm)])
        X, Y = x[..., 0] - s.cm[0], x[..., 1] - s.cm[1]
        t = X * e[0] + Y * e[1]
        t = np.where(t.real < -s.L, -s.L + 0 * t, np.where(t.real > s.L, s.L + 0 * t, t))
        return np.sqrt((X - t * e[0]) ** 2 + (Y - t * e[1]) ** 2) - s.R
    def face(s, n):
        e = np.array([np.cos(s.th), np.sin(s.th)]); q = np.array([-e[1], e[0]])
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return s.c + np.sign(np.cos(t - s.th))[:, None] * s.L * e + s.R * np.stack([np.cos(t), np.sin(t)], -1) + 0 * q

class Wall:
    U = np.zeros(2); om = 0.0
    def __init__(s, p, n):
        s.p, s.n = np.array(p, float), np.array(n, float)
    def mid(s, dt): pass
    def dist(s, x):
        return (x[..., 0] - s.p[0]) * s.n[0] + (x[..., 1] - s.p[1]) * s.n[1]

def psi(B, x):
    d = [pos(b.dist(x)) for b in B]
    tot = 0
    for i, b in enumerate(B):
        if isinstance(b, Wall):
            continue
        ch = 1.0
        if getattr(B, 'band', 0):      # option (p2.py): a band of declared width in place of the product share
            t = 1 - d[i] / B.band
            ch = f(np.where(t.real > 0, t, 0 * t))
        for j in range(len(B)):
            if j != i:
                ch = ch * f(d[j] / (d[i] + d[j] + 1e-300))
        tot = tot + ch * b.psi(x)
    return tot

def w(B, x):
    e = 1e-30
    gx = psi(B, x + np.array([1j * e, 0])).imag / e
    gy = psi(B, x + np.array([0, 1j * e])).imag / e
    return np.stack([gy, -gx], -1)

def Dw(B, x, de):
    a = (w(B, x + [de, 0]) - w(B, x - [de, 0])) / (2 * de)
    b = (w(B, x + [0, de]) - w(B, x - [0, de])) / (2 * de)
    return np.stack([a, b], -1)          # [.., i, j] = d w_i / d x_j

def detD(B, m, dt, de):
    J = Dw(B, m, de)
    return J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0], J

def solve(B, x, dt, de, it=60):
    """midpoint rule by Newton; returns y, residual, map determinant"""
    a = dt / 2
    m = x + a * w(B, x)
    for k in range(it):
        F = m - x - a * w(B, m)
        J = np.eye(2) - a * Dw(B, m, de)
        m = m - np.linalg.solve(J, F[..., None])[..., 0]
    F = m - x - a * w(B, m)
    A = a * Dw(B, m, de)
    det = np.linalg.det(np.eye(2) + A) / np.linalg.det(np.eye(2) - A)
    return 2 * m - x, np.abs(F).max(-1), det

def fluid(B, x, tol=0.0):
    ok = np.ones(len(x), bool)
    for b in B:
        ok &= b.dist(x).real > tol
    return ok

def scene(name, g, cc=None):
    R = 1.0; box = [Wall((-6, 0), (1, 0)), Wall((6, 0), (-1, 0))]
    if name == 'slide':      # disc along a wall at gap g
        B = [Disc((0, R + g), R, (1, 0), cc=0.0 if cc is None else cc), Wall((0, 0), (0, 1)), Wall((0, 8), (0, -1))] + box
        film = lambda X, T: np.stack([X, T * (R + g - np.sqrt(R * R - X * X))], -1)
    elif name == 'chan':     # disc between two walls, films on both sides
        B = [Disc((0, R + g), R, (1, 0), cc=0.0 if cc is None else cc), Wall((0, 0), (0, 1)), Wall((0, 2 * R + 2 * g), (0, -1))] + box
        film = lambda X, T: np.stack([X, T * (R + g - np.sqrt(R * R - X * X))], -1)
    elif name == 'squeeze':  # two discs head-on, upper one moves down
        B = [Disc((0, R + g / 2), R, (0, -1)), Disc((0, -R - g / 2), R), Wall((0, -8), (0, 1)), Wall((0, 8), (0, -1))] + box
        film = None
    elif name == 'pass':     # two discs passing, speeds +-1/2
        B = [Disc((0, R + g / 2), R, (0.5, 0)), Disc((0, -R - g / 2), R, (-0.5, 0)), Wall((0, -8), (0, 1)), Wall((0, 8), (0, -1))] + box
        film = None
    elif name == 'spin':     # disc spinning at a wall, rim speed 1
        B = [Disc((0, R + g), R, (0, 0), om=1.0), Wall((0, 0), (0, 1)), Wall((0, 8), (0, -1))] + box
        film = None
    elif name == 'corner':   # rod in a corner, moving out along the diagonal and turning
        B = [Rod((1 + g + 0.3, 0.2 + g + 0.3), 1.0, 0.2, 0.3, (0.6, 0.8), om=0.5), Wall((0, 0), (0, 1)), Wall((0, 0), (1, 0)), Wall((0, 8), (0, -1)), Wall((8, 0), (-1, 0))]
        film = None
    return B

def sample(B, g, dt, rng, n=40000):
    """points of the mid-step fluid: dense in thin places (within 3 gaps of two faces), plus a wide cloud"""
    for b in B: b.mid(dt)
    mv = [b for b in B if not isinstance(b, Wall)]
    c = mv[0].cm
    P = [c + rng.uniform(-2.5, 2.5, (n, 2)), c + rng.uniform(-1.3, 1.3, (4 * n, 2))]
    x = np.concatenate(P); x = x[fluid(B, x, 1e-9)]
    d = np.sort(np.stack([b.dist(x).real for b in B], -1), -1)
    near = d[:, 1] < 4 * max(g, 1e-3)
    far = ~near
    return np.concatenate([x[near], x[far][::8]])

def limit(name, g, cc, rng, V=1.0):
    """first travel / gap at which 1 + (dt/2)^2 det Dw <= 0 somewhere in the mid-step fluid"""
    B = scene(name, g, cc)
    out = []
    for s in np.geomspace(0.002, 8.0, 73):
        dt = s * g / V
        if name == 'squeeze' and s >= 1.9: break
        x = sample(B, g if name != 'squeeze' else g * (1 - s / 2), dt, rng)
        det, J = detD(B, x, dt, 1e-5 * g)
        D = 1 + (dt / 2) ** 2 * det
        k = int(D.argmin())
        tr = float(np.abs(J[..., 0, 0] + J[..., 1, 1]).max() / np.abs(J).max())
        out.append((float(s), float(D.min()), x[k].tolist(), float(np.abs(w(B, x)).max()), tr))
        if D.min() <= 0: break
    return out

def check(name, g, s, rng, cc=None, V=1.0, nsub=1):
    """K1: Newton solve; determinant; faces land on their own steps; walls fixed; control: plain lift"""
    B = scene(name, g, cc); dt = s * g / V; de = 1e-5 * g
    x = sample(B, g, dt, rng, 4000)
    for b in B: b.mid(0.0)
    x = x[fluid(B, x, 1e-9)]
    for b in B: b.mid(dt)
    y, res, det = solve(B, x, dt, de)
    J = Dw(B, x, de)
    lift = np.linalg.det(np.eye(2) + dt * J)
    r = dict(case=name, g=g, s=s, n=len(x), res=float(res.max()), det=float(np.abs(det - 1).max()), lift=float(np.abs(lift - 1).max()),
             lift_min=float(np.abs(lift - 1).min()), out=int((~fluid(B, y, -1e-12)).sum()) if False else None)
    land = 0.0
    for b in B:
        if isinstance(b, Wall): continue
        xf = b.face(400)
        yf, rf, _ = solve(B, xf, dt, de)
        land = max(land, float(np.abs(yf - b.step(xf, dt)).max()), float(rf.max()))
    r['land'] = land
    t = np.linspace(-5.9, 5.9, 50)
    xw = np.stack([t, 0 * t], -1) if name != 'corner' else np.stack([0 * t, t + 6], -1)
    yw, _, _ = solve(B, xw, dt, de)
    r['wall'] = float(np.abs(yw - xw).max())
    return r

def tri(name, g, s, h, rng, cc=None, n=3000):
    """K7: triangles of side h carried by their corners: area ratio"""
    B = scene(name, g, cc); dt = s * g; de = 1e-5 * g
    x = sample(B, g, dt, rng, 3000)[:n]
    for b in B: b.mid(dt)
    a = rng.uniform(0, 2 * np.pi, len(x))
    P = [x + h * np.stack([np.cos(a + q), np.sin(a + q)], -1) / np.sqrt(3) for q in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    ok = fluid(B, P[0]) & fluid(B, P[1]) & fluid(B, P[2])
    for b in B: b.mid(0.0)
    ok &= fluid(B, P[0]) & fluid(B, P[1]) & fluid(B, P[2])
    for b in B: b.mid(dt)
    Y = [solve(B, p[ok], dt, de)[0] for p in P]
    ar = lambda q: 0.5 * ((q[1][:, 0] - q[0][:, 0]) * (q[2][:, 1] - q[0][:, 1]) - (q[1][:, 1] - q[0][:, 1]) * (q[2][:, 0] - q[0][:, 0]))
    e = np.abs(ar(Y) / ar([p[ok] for p in P]) - 1)
    return dict(case=name, g=g, s=s, h=h, n=int(ok.sum()), med=float(np.median(e)), p99=float(np.quantile(e, 0.99)), max=float(e.max()))

if __name__ == '__main__':
    what, out = sys.argv[1], sys.argv[2]
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    res = []
    if what.startswith('limit'):
        for name, ccs in (('slide', (None, 1.0)), ('chan', (None, 1.0, 0.5)), ('squeeze', (None,)), ('pass', (None,)), ('spin', (None,)), ('corner', (None,))):
            if name != what.split(':')[1]: continue
            for g in (0.3, 0.1, 0.03, 0.01, 0.003):
                for cc in ccs:
                    L = limit(name, g, cc, rng)
                    s, D, xk, wm, tr = L[-1]
                    row = dict(case=name, g=g, cc=cc, s_last=s, D_last=D, hit=bool(D <= 0), at=xk, wmax=wm, trace=tr, D_half=[(a, b) for a, b, *_ in L if b < 0.5][:1])
                    res.append(row); print(row, flush=True)
    if what == 'check':
        for name in ('slide', 'chan', 'squeeze', 'pass', 'spin', 'corner'):
            for g in (0.3, 0.05):
                for s in (0.02, 0.2):
                    cc = 1.0 if name == 'slide' else None
                    row = check(name, g, s, rng, cc); res.append(row); print(row, flush=True)
    if what == 'tri':
        for name, g in (('pass', 0.3), ('slide', 0.3), ('squeeze', 0.3)):
            for s in (0.2, 0.1, 0.05):
                for h in (0.1, 0.05, 0.025):
                    row = tri(name, g, s, h, rng, 1.0 if name == 'slide' else None); res.append(row); print(row, flush=True)
    json.dump(res, open(out, 'w'))
