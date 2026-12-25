"""Moving solid in a quasi-steady viscous lattice fluid (no fluid inertia): frame + scaled deformation in the body frame.
python move.py OUT.jsonl key=value,... ; mode spin (rod, spin held at w, two runs that differ by a small kick), free (disc, free spin), throw (disc thrown at the wall)"""
import sys, json, time, numpy as np, scipy.linalg as sl, body, lat, one
J = np.array([[0., -1.], [1., 0.]])
class Law:
    """energy (1/2) E:D:E a unit area over scaled displacement y; nl: Green strain of the scaled field, se = sqrt(eps)"""
    def __init__(s, S, nl): s.S, s.nl, s.K0 = S, nl, S.K()
    def __call__(s, y, se):
        S = s.S
        if not s.nl: g = s.K0 @ y; return .5 * float(y @ g), g, s.K0
        Y = y.reshape(-1, 2)[S.T]; H = np.einsum('tai,taj->tij', Y, S.g)                      # d y_i / d X_j
        e = np.stack([H[:, 0, 0], H[:, 1, 1], H[:, 0, 1] + H[:, 1, 0]], 1) + se * .5 * np.stack([(H[:, :, 0] ** 2).sum(1), (H[:, :, 1] ** 2).sum(1), 2 * (H[:, :, 0] * H[:, :, 1]).sum(1)], 1)
        t = e @ S.D; Fd = np.eye(2) + se * H; g = S.g; B = np.zeros((len(g), 3, 6))
        for c in (0, 1): B[:, 0, c::2] = Fd[:, None, c, 0] * g[:, :, 0]; B[:, 1, c::2] = Fd[:, None, c, 1] * g[:, :, 1]; B[:, 2, c::2] = Fd[:, None, c, 0] * g[:, :, 1] + Fd[:, None, c, 1] * g[:, :, 0]
        f = np.zeros(2 * S.N); np.add.at(f, S.dof, np.einsum('t,tai,ta->ti', S.A, B, t)); k = np.einsum('t,tai,ab,tbj->tij', S.A, B, S.D, B)
        T = np.stack([np.stack([t[:, 0], t[:, 2]], 1), np.stack([t[:, 2], t[:, 1]], 1)], 1); w, V = np.linalg.eigh(T); T = np.einsum('tik,tk,tjk->tij', V, np.maximum(w, 0), V)   # tensile part only: the matrix stays positive
        gg = se * np.einsum('t,tai,tij,tbj->tab', S.A, g, T, g); k[:, 0::2, 0::2] += gg; k[:, 1::2, 1::2] += gg; K = np.zeros((2 * S.N,) * 2)
        for a, z in zip(S.dof, k): K[np.ix_(a, a)] += z
        return .5 * float(S.A @ (e * t).sum(1)), f, K

def run(S, law, eps, h, mu, dt, steps, V0, w0, c0, hold=False, kick=0., T=np.float64, box=(0, 4, 0, 4), vlim=.35, geo_keep=None):
    N = S.N; se = T(np.sqrt(eps)); E = sl.null_space(S.R.T @ S.M).astype(T); M = S.M.astype(T); K0 = law.K0; c, th = np.array(c0, T), T(0); y = np.zeros(2 * N, T); U = np.array([*V0, w0], T); b = np.zeros(2 * N, T); X = S.X.astype(T); dt = T(dt)
    if kick: lam, Z = sl.eigh(E.T @ K0 @ E, E.T @ S.M @ E); b = (kick * E @ Z[:, :6].sum(1)).astype(T)
    H = []; newt = 0; minp = np.inf; rise = -np.inf; E00 = None
    for n in range(steps):
        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], T); r = (X + se * y.reshape(-1, 2)) @ Q.T
        fl = lat.Fluid((c + r[S.bnd]).astype(float), box, h, c=c.astype(float)); F = fl.solve_setup(0., mu, T).dtn()
        BR = np.zeros((2 * N, 3), T); BR[0::2, 0] = 1; BR[1::2, 1] = 1; BR[:, 2] = (r @ J.T.astype(T)).ravel(); q2 = np.kron(np.eye(N, dtype=T), Q); Bb = se * (q2 @ E)      # node velocities = BR U + Bb a, b = E a
        a0 = np.linalg.lstsq(E, b, rcond=None)[0]; v0 = BR @ U + Bb @ a0; sd = (Bb @ a0).reshape(-1, 2); acc = (-U[2] ** 2 * r + 2 * U[2] * sd @ J.T.astype(T)).ravel()      # explicit centripetal and Coriolis terms
        W = np.zeros((3 + 2 * fl.nf, 3 + E.shape[1]), T); W[:3, :3] = np.eye(3); W[3:, 3:] = Bb[S.fd]; B = np.concatenate([BR, Bb], 1); A = B.T @ M @ B / dt + W.T @ F @ W; rhs = B.T @ (M @ (v0 / dt - acc)); en, gy, _ = law(y, se); E0 = float(.5 * v0 @ M @ v0) + en
        E00 = E00 or E0; x = np.r_[U, a0]; fr = np.arange(len(x)) if not hold else np.r_[0, 1, np.arange(3, len(x))]
        for it in range(12 if law.nl else 1):
            y1 = y + dt * (E @ x[3:]); _, g, K = law(y1, se); G = A @ x - rhs; G[3:] += (E.T @ g).astype(T); Hs = A.copy(); Hs[3:, 3:] += dt * (E.T @ K @ E).astype(T); L = np.linalg.cholesky(Hs[np.ix_(fr, fr)]); dx = -sl.cho_solve((L, True), G[fr]).astype(T); x[fr] += dx; newt += 1
            if abs(dx).max() <= 1e-11 * abs(x).max(): break
        U1, a1 = x[:3].astype(T), x[3:].astype(T); v1 = B @ x; b = E @ a1; y = y + dt * b; u = W @ x; diss = float(u @ F @ u) * float(dt); en1 = law(y, se)[0]; E1 = float(.5 * v1 @ M @ v1) + en1; tq = float((A @ x - rhs)[2]) if hold else 0.
        rise = max(rise, E1 - E0 - float(dt) * tq * float(U1[2])); c = c + dt * U1[:2]; th = th + dt * U1[2]; U = U1; H.append([float(E1), float(c[0]), float(c[1]), float(th), *map(float, U1), float(abs(se * y).max()), en1, diss])
        if geo_keep is not None: geo_keep.append((y.copy().astype(float), b.copy().astype(float)))
        if n == 0: s0 = dict(F=F, E=E)
        if not np.isfinite(x).all() or abs(se * y).max() > vlim or float((c[1] + r[:, 1].min())) < 1e-4: break
    return dict(H=np.array(H), y=y, b=b, c=c, th=th, U=U, rise=rise / E00, newton=newt, steps=n + 1, E00=E00, first=s0)

def spin(ratio, nl, h, wdt=.04, turns=4, mu=.003, nx=32):
    X, T, bn, _ = body.bar(2., .125, int(nx), 2); S = body.Solid(X, T, bn); law = Law(S, bool(nl)); E = sl.null_space(S.R.T @ S.M); lam = sl.eigh(E.T @ law.K0 @ E, E.T @ S.M @ E, eigvals_only=True); w = 1.; eps = lam[0] * ratio ** 2 / w ** 2; n = int(round(2 * np.pi / wdt * turns)); per = 2 * np.pi / wdt
    ka, kb = [], []; a = run(S, law, eps, h, mu, wdt / w, n, (0, 0), w, (2., 2.), hold=True, geo_keep=ka); b = run(S, law, eps, h, mu, wdt / w, n, (0, 0), w, (2., 2.), hold=True, kick=1e-7, geo_keep=kb); m = min(len(ka), len(kb)); se = np.sqrt(eps)
    d = np.array([se * np.linalg.norm(kb[i][0] - ka[i][0]) for i in range(m)]); s = slice(m // 3, m); gr = float(np.polyfit(np.arange(m)[s] / per, np.log(d[s]), 1)[0]) if m > 12 else None
    F = a['first']['F']; ne = E.shape[1]; Me = E.T @ S.M @ E; Jn = np.kron(np.eye(S.N), J); G = 2 * w * E.T @ S.M @ Jn @ E; C = E[S.fd].T @ F[3:, 3:] @ E[S.fd]; Ac = np.block([[np.zeros((ne, ne)), np.eye(ne)], [-np.linalg.solve(Me, E.T @ law.K0 @ E / eps - w * w * Me + 0 * C), -np.linalg.solve(Me, G + C)]]); ev = float(np.linalg.eigvals(Ac).real.max())
    st = 1 / wdt * m; return dict(mode='spin', ratio=ratio, nl=nl, h=h, eps=eps, wdt=wdt, mu=mu, turns_done=m / per, growth_a_turn=gr, linear_theory_a_turn=ev * 2 * np.pi / w, undamped_a_turn=2 * np.pi * np.sqrt(max(0, 1 - 1 / ratio ** 2)), diff=[float(d[min(m - 1, int(per * k))]) for k in (.5, 1, 2, 3, 4)], largest_s=[float(q['H'][:, 7].max()) for q in (a, b)], bend=float(a['H'][-1, 7]), energy_first_last=[float(a['H'][0, 0]), float(a['H'][-1, 0])], rise=[a['rise'], b['rise']], newton=a['newton'] / a['steps'])
def summary(o, S, eps): H = o['H']; z = S.stress(np.asarray(o['y'], float)); return dict(eps=eps, steps=o['steps'], c=[float(q) for q in o['c']], th=float(o['th']), U=[float(q) for q in o['U']], E=[float(o['E00']), float(H[-1, 0])], rise=float(o['rise']), stretch=float(H[-1, 7]), largest=float(H[:, 7].max()), sig=float(abs(z).max()), sigv=z[:, 0].tolist()[:40], elastic=float(H[-1, 8]), newton=o['newton'] / o['steps'], lowest=float(H[:, 2].min()))
def disc(mode, eps, h, T, steps, dt=None, nl=1):
    X, Tr, b, _ = body.disc(1., int(round(1 / h))); S = body.Solid(X, Tr, b); law = Law(S, bool(nl))
    if mode == 'free': o = run(S, law, eps, h, .05, dt or .05, int(steps), (0, 0), 1., (2., 2.), T=T)
    else: o = run(S, law, eps, h, .1, dt or .005, int(steps), (0, -2.), 1., (2., 1.4), T=T)
    return dict(mode=mode, h=h, f32=T is np.float32, nl=nl, dt=dt, **summary(o, S, eps))
if __name__ == '__main__':
    for a in sys.argv[2:]:
        t = time.time(); k = dict(q.split('=') for q in a.split(',')); m = k.pop('mode'); f = k.pop('f32', '0') == '1'; k = {i: float(j) for i, j in k.items()}
        r = spin(**k) if m == 'spin' else disc(m, T=np.float32 if f else np.float64, **k); r.update(job=a, sec=round(time.time() - t, 1)); open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); r.pop('sigv', 0); print(r, flush=True)
