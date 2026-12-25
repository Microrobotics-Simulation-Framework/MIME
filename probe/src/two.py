"""Several bodies in one box (one or two), the same step as one2.Run with block unknowns: shape rate, twist, one solve. python two.py OUT.json key=value ..."""
import sys, json, gzip, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl, one2, reg, solid as So
BD = sl.block_diag
class Body(one2.Run):                                      # place, shape and the turning rules of one2.Run for one body
    def __init__(s, X, T, bnd, c0, rho_s, G, lam, soft, law): s.S = So.Solid(X, T, bnd, rho_s, G, lam, soft, law=law); s.c, s.th, s.y, s.spin = np.array(c0, float) + s.S.c0, 0., np.zeros(2 * s.S.N), True
class Many:
    def __init__(s, bodies, box, h, dt, rho, mu, start, part=.75):
        s.B, s.h, s.dt, s.rho, s.mu, s.part = bodies, h, dt, rho, mu, part; s.nx, s.ny = [int(round(q / h)) for q in box]; s.t = 0.; s.log = []; m = s.m = s.mesh(); s.v = np.concatenate([start(b.x()).ravel() for b in bodies]); P = np.einsum('qa,tad->tqd', reg.LQ, m.P); L, E = reg.points(m.P, m.S, m.cell, m.A, h, reg.LQ, reg.WQ, start(P.reshape(-1, 2)).reshape(P.shape)); s.b, s.Es = rho * L, .5 * rho * E; s.M = sp.block_diag([b.S.M for b in bodies]).tocsr(); s.E0 = s.Es + .5 * float(s.v @ (s.M @ s.v))
    def mesh(s): Z = [b.x()[b.S.bnd] for b in s.B]; return reg.Pair(Z, s.h, s.nx, s.ny, s.part) if len(Z) > 1 else reg.Mesh(Z[0], s.h, s.nx, s.ny, s.part)
    def step(s, tol=1e-13, itmax=80):
        dt, m, B, M = s.dt, s.m, s.B, s.M; nb = len(B); f = s.f = one2.Fluid(m, s.rho, s.mu).setup(dt); b = f.Tr.T @ np.stack([np.bincount(f.D.ravel(), s.b[..., k].ravel(), f.N) for k in (0, 1)], 1); bb = b.T.ravel(); gF = f.load(bb[f.ia], bb[f.il]); NN = [2 * q.S.N for q in B]; o = np.r_[0, np.cumsum(NN)]; N = o[-1]; cut = lambda z, i: z[o[i]:o[i + 1]]
        R = BD(*[q.S.rigid(q.x() - q.c) for q in B]); q2 = sp.block_diag([sp.kron(sp.identity(q.S.N), q.Q()) for q in B]).tocsr(); fd = np.concatenate([q.S.fd + a for q, a in zip(B, o)]); P = sp.csr_matrix((np.ones(len(fd)), (np.arange(len(fd)), fd)), (len(fd), N)); Mt = M + P.T @ sp.csr_matrix(f.F) @ P; g = M @ s.v + P.T @ gF; fx = P.T @ f.flux; ss = np.concatenate([np.full(n, q.S.s) for q, n in zip(B, NN)]); Bb = (q2 @ sp.diags(ss)).tocsr()
        MR = Mt @ R; Kbb = (Bb.T @ Mt @ Bb).tocsr(); KbR = Bb.T @ MR; KRR = R.T @ MR; gb, gR = Bb.T @ g, R.T @ g; xb = q2.T @ fx; Ga = BD(*[q.S.gauge / np.sqrt((q.S.gauge ** 2).sum(0)) for q in B]); n3 = 3 * nb; bt, U, lm = np.zeros(N), np.zeros(n3), np.zeros(n3 + 1); E0 = sum(q.S.energy(q.y) for q in B); sx = 1 / np.abs(fx).max(); hist = []
        shape = lambda bt: [q.y + dt * cut(bt, i) for i, q in enumerate(B)]
        cen = lambda U, bt, ys: np.concatenate([q.S.s * q.centri(U[3 * i + 2], cut(bt, i), ys[i]) for i, q in enumerate(B)])
        for it in range(itmax):
            ys = shape(bt); z = [q.S.force(q.y, y) for q, y in zip(B, ys)]; K = sp.block_diag([k for _, k in z]); fe = np.concatenate([a for a, _ in z]) - cen(U, bt, ys); rb = gb - Kbb @ bt - KbR @ U - dt * fe - Ga @ lm[:n3] - sx * xb * lm[n3]; rR = gR - KbR.T @ bt - KRR @ U
            A = sp.bmat([[Kbb + dt * dt * K, KbR, Ga, sx * xb[:, None]], [KbR.T, KRR, None, None], [Ga.T, None, None, None], [sx * xb[None], None, None, None]]).tocsc(); d = np.sqrt(np.maximum(np.abs(A.diagonal()), 0)); d = np.where(d > 0, 1 / np.where(d > 0, d, 1), 1); D = sp.diags(d); rhs = np.r_[rb, rR, -Ga.T @ bt, -sx * (xb @ bt)]; W = (D @ A @ D).tocsc(); lu = spl.splu(W); q = lu.solve(d * rhs); q = d * (q + lu.solve(d * rhs - W @ q)); al = 1.
            while al > 1e-3 and not np.isfinite(sum(p.S.energy(y) for p, y in zip(B, shape(bt + al * q[:N])))): al /= 2
            bt, U, lm = bt + al * q[:N], U + al * q[N:N + n3], lm + al * q[N + n3:]; dn = np.abs(Bb @ q[:N] + R @ q[N:N + n3]).max(); hist.append(float(dn / np.abs(Bb @ bt + R @ U).max()))
            if hist[-1] < tol or (it > 3 and hist[-1] < 1e-11 and hist[-1] > .3 * hist[-2]): break
        f.lu.free(); v = Bb @ bt + R @ U; u = f.back(v[fd]); ys = shape(bt); ks0, ks1 = .5 * float(s.v @ (M @ s.v)), .5 * float(v @ (M @ v)); w = v - s.v; qs = float(w @ (M @ w)) / 2; Ee = sum(q.S.energy(y) for q, y in zip(B, ys)); fe = np.concatenate([q.S.force(q.y, y, False)[0] for q, y in zip(B, ys)]); gap = dt * float(bt @ fe) - (Ee - E0); Wc = dt * float(bt @ cen(U, bt, ys))
        kf = f.en(u); fit = s.Es - float(bb @ u.T.ravel()) + kf; visc = dt * s.mu * float(u.T.ravel() @ (f.V @ u.T.ravel())); led = (ks1 + kf + Ee) - (ks0 + s.Es + E0) + qs + fit + visc + gap - Wc; maps = []; vn = []
        for i, q in enumerate(B):
            Ui = U[3 * i:3 * i + 3]; c0 = q.c; wh = q.turn(Ui[2], cut(bt, i), dt, ys[i]); q.c = q.c + dt * Ui[:2]; q.th += dt * Ui[2]; q.y = ys[i]; vn.append(((wh.reshape(-1, 2) @ q.Q().T) + Ui[:2]).ravel())
            maps.append((lambda x, Ui=Ui, c0=c0: x + dt * 0 + Ui[:2] + Ui[2] * np.stack([-(x - c0)[:, 1], (x - c0)[:, 0]], 1), lambda x, q=q, c0=c0, Qi=q.Q(dt * Ui[2]): q.c + (x - c0) @ Qi.T, cut(v, i)[q.S.fd].reshape(-1, 2)))
        s.v = np.concatenate(vn); trs = .5 * float(s.v @ (M @ s.v)) - ks1; s.t += dt; n = s.m = s.mesh(); ps = m.parts if nb > 1 else [m]; vc = np.concatenate([p.carried(p.Z + a[2], a[0], 1) - p.Y for p, a in zip(ps, maps)]); ut = f.transport(u, dt, vc); et = f.en(ut); z = [reg.moved(p.P, p.K, p.BC, p.VI, p.Y, p.carried(q.x()[q.S.bnd], a[1], 1)) for p, q, a in zip(ps, B, maps)]; Qo, J = np.concatenate([a[0] for a in z]), np.concatenate([a[1] for a in z]); jm = min(a[2] for a in z)
        if nb > 1: Qo, J = Qo[m.o], J[m.o]
        if not jm > 0: raise RuntimeError('fold %.2e' % jm)
        L, E, Sm, ar, npoly = reg.overlay(m.P, m.S, m.cell, f.loc(ut), Qo, J, 1 / np.sqrt(J), n.P, n.S, n.cell, n.ptr, n.nx, n.ny, n.h, reg.LQ, reg.WQ); s.b = L * s.rho; s.Es = et
        s.log.append(dict(t=s.t, E=ks1 + kf + Ee + trs, Ee=Ee, Ekf=kf, Eks=ks1, fit=fit, visc=visc, gap=gap, gapc=-Wc - trs, qs=qs, led=led, tr=et - kf, carry=.5 * s.rho * E - et, lm=float(np.abs(s.b.sum((0, 1)) - s.rho * Sm).max()), cover=ar - n.A.sum(), area=[q.S.area(q.y) for q in B], it=it + 1, res=hist[-1], Jmin=float(J.min()), Jmax=float(J.max()), U=U.tolist(), c=[q.c.tolist() for q in B], th=[q.th for q in B], film=getattr(n, 'gap', 0.), Ls=[float(q.S.rigid(q.x() - q.c)[:, 2] @ (q.S.M @ cut(s.v, i))) for i, q in enumerate(B)], lerr=f.err, terr=f.terr)); return s.log[-1]
D = dict(R=2., R2=2., g=.2, V=0., W=0., O1=0., O2=0., h=1., H=.5, dt=.04, steps=50, mu=.05, rho_s=1., G=10., nu=.3, soft=1., soft2=-1., law='maj', part=.75, turn=.35, bodies=2, budget=3000.)
def build(p):
    """two discs in a box 14 x 11, gap g along a line at the angle `turn`; body 1 comes at V along it and slides at W across it, body 2 at rest; spins O1, O2; the fluid starts from the nearest function to rest"""
    lam = 2 * p['G'] * p['nu'] / (1 - 2 * p['nu']); d = np.array([np.cos(p['turn']), np.sin(p['turn'])]); a = p['R'] + p['R2'] + p['g']; mid = np.array([7.03, 5.57]); cs = [mid - d * a / 2, mid + d * a / 2]; Rs = [p['R'], p['R2']]; sf = [p['soft'], p['soft'] if p['soft2'] < 0 else p['soft2']]; B = [Body(*So.disc(Rs[i], p['H']), cs[i], p['rho_s'], p['G'], lam, sf[i], p['law']) for i in range(int(p['bodies']))]; v1 = p['V'] * d + p['W'] * np.array([-d[1], d[0]])
    def start(x):
        o = np.zeros_like(x)
        for c, R, v, om in ((cs[0], Rs[0], v1, p['O1']), (cs[1], Rs[1], 0 * v1, p['O2'])): k = np.hypot(*(x - c).T) <= R * (1 + 1e-9); o[k] = v + om * np.stack([-(x - c)[k, 1], (x - c)[k, 0]], 1)
        return o
    return Many(B, (14, 11), p['h'], p['dt'], 1., p['mu'], start, p['part'])
def main(p):
    t0 = time.time(); r = build(p); v0 = r.v.copy(); stop = 'end'; ps = float(np.sqrt(r.M.sum() / 2 * (v0 @ (r.M @ v0))))
    for i in range(int(p['steps'])):
        try: r.step()
        except Exception as e: stop = repr(e)[:200]; break
        if time.time() - t0 > p['budget']: stop = 'budget'; break
    L = r.log; return dict(p=p, stop=stop, steps=len(L), E0=r.E0, pscale=ps, area0=[float(q.S.A.sum()) for q in r.B], log={k: [q[k] for q in L] for k in (L[0] if L else {})}, final=[q.x().tolist() for q in r.B])
def show(o):
    if not o['log']: return str(o['p']) + o['stop']
    g = {k: np.array(v) for k, v in o['log'].items()}; E0 = o['E0']; E = np.r_[E0, g['E']]; m = lambda k: abs(g[k]).max() / E0
    return ' '.join(f'{k}={v}' for k, v in o['p'].items() if v != D[k]) + ' | %d %s | E %.4f rise %+.0e up %d | hand-over %.0e %.0e %.0e led %.0e cover %.0e | least fit %+.0e gap %+.0e spin %+.0e | film %.4f to %.4f least %.4f | it %d res %.0e J %.2f %.2f | area %s | w %s' % (o['steps'], o['stop'], E[-1] / E0, np.diff(E).max() / E0, (np.diff(E) > 1e-12 * E0).sum(), m('tr'), m('carry'), g['lm'].max() / o['pscale'], m('led'), abs(g['cover']).max(), g['fit'].min() / E0, g['gap'].min() / E0, g['gapc'].min() / E0, g['film'][0], g['film'][-1], g['film'].min(), g['it'].max(), g['res'].max(), g['Jmin'].min(), g['Jmax'].max(), ' '.join('%+.1e' % (a / b - 1) for a, b in zip(g['area'][-1], o['area0'])), np.round(g['U'][-1], 3).tolist())
if __name__ == '__main__':
    out = []
    for a in sys.argv[2:]:
        p = dict(D)
        for q in a.split(): k, v = q.split('='); p[k] = v if k == 'law' else float(v)
        o = main(p); out.append(o); print(show(o), flush=True)
        if sys.argv[1] != '-':
            with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
