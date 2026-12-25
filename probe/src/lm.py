"""Flight-kick-flight step rule in the 2-D cut-cell rig (cut2d.py, unchanged): transport as straight flights of integration points.
Rule LM: points x (weights m) of the fluid with velocity u0(x), body with its own mass.
 1 flight  xh = x + dt/2 u0(x); the body's pose by dt/2 of its twist
 2 kick    one symmetric solve in the space of the half pose: 2 m (vh(xh) - u0) + dt K vh + rows = 0; every point: v1 = 2 vh(xh) - u0
 3 flight  y = xh + dt/2 v1; the body the same
 4 reset   u1 = the M-nearest field of the new space (with rows); new points on the new pieces
options: th (share of the viscosity in the kick, the rest in the reset), keep=1 (points kept for the whole run, only velocities reset),
 ng points a side of a piece, uni=1 evenly spaced points, plant=1 control (second flight along the wrong velocity), be first steps with all viscosity in the reset, close=1 (energy closing of the reset, orthogonal to rigid motions), wall=0 (no walls: every rigid motion is in the space), rst=0 reset without rows
python lm.py OUT key=value ... , key=value ...
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, json, time, gzip, cut2d
from cut2d import Rig, REG


class L(Rig):
    wall = 1
    def sw(s, X):
        if s.wall: v, g = Rig.sw(s, X); return np.maximum(v, 0.), np.where((v > 0)[:, None] & np.all((X > 0) & (X < s.L), 1)[:, None], g, 0.) if 1 else g
        return np.full(len(X), 1e12), np.zeros((len(X), 2))
    def at(s, X, pose):
        c = np.clip(np.floor(X / s.h).astype(int), 0, s.n - 1)
        out = ~np.all((X > 0) & (X < s.L), 1) if s.wall else np.zeros(len(X), bool); Y = X
        if out.any(): Y = X.copy(); Y[out] = 0.                                       # outside the box: the wall's speed, 0
        E, _, _ = s.ops(Y, c[:, 0], c[:, 1], pose, grad=False)
        if out.any(): k = sp.diags((~out).astype(float)); E = [k @ e for e in E]
        return E
    def mass(s, E, m, body):
        W = sp.diags(m); M = (E[0].T @ W @ E[0] + E[1].T @ W @ E[1]).tolil(); j = s.nd - 3; M[j:, j:] = M[j:, j:].toarray() + np.diag(body); return M.tocsr()
    def saddle(s, A, B, fix=None):
        """f(load, given) -> field, reactions at the given entries; true matrix, regular factor, refined"""
        d = A.diagonal(); i = np.flatnonzero(d > 1e-300); u = np.zeros(s.nd)
        if fix is not None: i = i[~np.isin(i, [s.nd - 3, s.nd - 2])]
        sc = 1 / np.sqrt(d[i]); D = sp.diags(sc); Ai = (D @ A[i][:, i] @ D).tocsr(); m = 0 if B is None else B.shape[0]
        if m: Bi = B[:, i] @ D; T = sp.bmat([[Ai, Bi.T], [Bi, None]], format='csr'); Z = sp.bmat([[Ai + REG * sp.eye(len(i)), Bi.T], [Bi, -1e-11 * sp.eye(m)]], format='csc')
        else: T = Ai; Z = (Ai + REG * sp.eye(len(i))).tocsc()
        lu = spl.splu(Z)
        def f(load, hom=False):
            u = np.zeros(s.nd); rb = np.zeros(m); l = load
            if fix is not None and not hom:
                u[s.nd - 3:s.nd - 1] = fix; l = load - A @ u; rb = -(B @ u) if m else rb
            r = np.r_[sc * l[i], rb]; x = lu.solve(r)
            for _ in range(4): x = x + lu.solve(r - T @ x)
            u[i] = sc * x[:len(i)]; res = A @ u - load + (B.T @ x[len(i):] if m else 0.); s.last = float(np.abs((r - T @ x)[:len(i)]).max() / (np.abs(r).max() + 1e-300))
            return u, res
        return f


def rigid(X, V, c):  # momentum and moment (about the origin) of point velocities with weights c
    return np.array([c @ V[:, 0], c @ V[:, 1], c @ (X[:, 0] * V[:, 1] - X[:, 1] * V[:, 0])])


def vload(E, X, m, body, pose, R):
    """load of a steady compact vortex round the body's centre: speed w r with w = (1 - r^2 / R^2)^3"""
    r = X - pose[:2]; w = np.maximum(1 - (r * r).sum(1) / R ** 2, 0) ** 3; l = -E[0].T @ (m * w * r[:, 1]) + E[1].T @ (m * w * r[:, 0]); l[-1] += body[2]; return l


def run(n=24, spt=60, turns=1., a=.12, b=.12, mu=7e-4, rhob=5., V=0., ang=.7, x0=.52, y0=.47, th0=.3, pin=1, w0=1., th=1., keep=0, close=0, wall=1, rst=1, steps=0, log=0, budget=3000., ng=5, be=0, uni=0, plant=0, vort=0.):
    cut2d.NG = ng; g_, w_ = np.polynomial.legendre.leggauss(ng); cut2d.GX, cut2d.GW = (g_ + 1) / 2, w_ / 2; th_ = th
    s = L(n, a, b, mu=mu, rhob=rhob); s.wall = wall; dt = 2 * np.pi / spt; Ns = steps or int(round(turns * spt)); pose = np.array([x0, y0, th0]); nd = s.nd; t0 = time.time()
    body = rhob * np.pi * a * b * np.array([1., 1., (a * a + b * b) / 4]); U0 = np.array([V * np.cos(ang), V * np.sin(ang), w0]); fix = U0[:2].copy() if pin else None
    def fresh(pose):
        S = s.build(pose, pose); k = ~S['inb']; E = [e[k] for e in S['E']]; return S, S['X'][k], S['W'][k], E
    def lay(pose):                                                                   # uni=1: evenly spaced points of equal weight on every piece (for the points only)
        if not uni: return fresh(pose)
        S = s.build(pose, pose); q = cut2d.GX, cut2d.GW; cut2d.GX, cut2d.GW = (np.arange(ng) + .5) / ng, np.full(ng, 1. / ng); X, W, ci, cj = s.points([pose]); cut2d.GX, cut2d.GW = q
        E, _, inb = s.ops(X, ci, cj, pose, grad=False); k = ~inb; return S, X[k], W[k], [e[k] for e in E]
    def even(X, m, pose):                                                            # spread of the points: mass in cells wholly in the fluid over the cell's area, less 1: rms, least, largest
        c = np.clip(np.floor(X / s.h).astype(int), 0, n - 1); q = np.bincount(c[:, 0] * n + c[:, 1], m, n * n) / s.h ** 2; g = (np.arange(n) + .5) * s.h; C = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
        q = q[s.sb(C, pose)[0] > .8 * s.h * max(a, b) / min(a, b)] - 1; return [float(np.sqrt((q * q).mean())), float(q.min()), float(q.max())]
    S, X, m, E = lay(pose); M = s.mass(E, m, body); a0 = np.zeros(nd); a0[-3:] = U0; u, _ = s.saddle(M, S['B'], fix)(M @ a0 if not vort else vload(E, X, m, body, pose, vort)); u0 = np.c_[E[0] @ u, E[1] @ u]; tw = u[-3:].copy()
    en = lambda m, v, t: .5 * float(m @ (v * v).sum(1)) + .5 * float(body @ t ** 2)
    bm = lambda p, t: np.array([body[0] * t[0], body[0] * t[1], body[0] * (p[0] * t[1] - p[1] * t[0]) + body[2] * t[2]])
    E0 = e0 = en(m, u0, tw); rec = dict(U=[], E=[], up=[], gain=[], visc=[], W=[], mom=[], led=[], dm=[], stray=[], pose=[], E0=E0, res=0.); P0 = rigid(X, u0, m) + bm(pose, tw); rec['P0'] = P0.tolist()
    for it in range(Ns):
        th = 0. if it < be else th_
        xh = X + dt / 2 * u0; ph = pose + dt / 2 * tw; Sh = s.build(ph, ph); Eh = s.at(xh, ph); Mh = s.mass(Eh, m, body); lo = Eh[0].T @ (m * u0[:, 0]) + Eh[1].T @ (m * u0[:, 1]); lo[-3:] += body * tw
        vh, r = s.saddle(2 / dt * Mh + th * Sh['K'], Sh['B'], fix)(2 / dt * lo); W1 = dt * float(r[-3:-1] @ fix) if pin else 0.; vp = np.c_[Eh[0] @ vh, Eh[1] @ vh]; v1 = 2 * vp - u0; t1 = 2 * vh[-3:] - tw; rec['res'] = max(rec['res'], s.last)
        y = xh + dt / 2 * (vp if plant else v1); pn = ph + dt / 2 * t1; dis = dt * th * float(vh @ Sh['K'] @ vh); e1 = en(m, v1, t1)
        J = rigid(xh, v1 - u0, m) + bm(ph, t1 - tw); led = rigid(y, v1, m) + bm(pn, t1) - rigid(X, u0, m) - bm(pose, tw) - J              # what the flights make: must be rounding
        Sn, Xn, mn, En = fresh(pn); Ey = s.at(y, pn); l1 = Ey[0].T @ (m * v1[:, 0]) + Ey[1].T @ (m * v1[:, 1]); l1[-3:] += body * t1
        M1 = s.mass(Ey, m, body) if keep else s.mass(En, mn, body); A1 = M1 + (1 - th) * dt * Sn['K'] if th < 1 else M1; f = s.saddle(A1, Sn['B'] if rst else None, fix); u, r = f(l1); W2 = float(r[-3:-1] @ fix) if pin else 0.; rec['res'] = max(rec['res'], s.last)
        if close:                                                                    # the reset's energy put at its bound, along a direction orthogonal to the rigid motions
            g, _ = f(M1 @ u, True); S3 = []; Rg = [np.r_[np.zeros(nd - 3), e] for e in np.eye(3)]; Xe = X if keep else Xn
            for k in range(3):
                F = [np.ones(len(mn)) if k == 0 else np.zeros(len(mn)), np.ones(len(mn)) if k == 1 else np.zeros(len(mn))]
                if k == 2: F = [-(Xn[:, 1] - pn[1]), Xn[:, 0] - pn[0]]
                l = En[0].T @ (mn * F[0]) + En[1].T @ (mn * F[1]); l[-3 + k] += body[k]; S3.append(f(l, True)[0])
            S3 = np.array(S3).T; G = S3.T @ (M1 @ S3); z = g - S3 @ np.linalg.solve(G, S3.T @ (M1 @ g)); zz = float(z @ (M1 @ z)); T = 2 * (e1 + W2); q = 1 - (float(u @ M1 @ u) - T) / zz if zz > 0 else 1.; rec.setdefault('gam', []).append(np.sqrt(max(q, 0.))); u = u - (1 - np.sqrt(max(q, 0.))) * z
        en1 = .5 * float(u @ (M1 @ u))
        if keep: Xn, mn, En = y, m, Ey
        un = np.c_[En[0] @ u, En[1] @ u]; tn = u[-3:].copy(); e2 = en(mn, un, tn); Pn = rigid(Xn, un, mn) + bm(pn, tn)
        rec['E'].append(e2); rec['up'].append(e2 - e0 - W1 - W2); rec['gain'].append(e2 - e1 - W2); rec['visc'].append(dis); rec['W'].append(W1 + W2); rec['mom'].append(Pn.tolist()); rec['led'].append(np.abs(led).tolist()); rec['dm'].append(float(mn.sum() - m.sum()))
        rec['stray'].append(int((s.sb(y, pn)[0] < 0).sum() + (~np.all((y > 0) & (y < s.L), 1)).sum())); rec['U'].append(tn.tolist()); rec['pose'].append(pn.tolist()); X, m, u0, tw, pose, e0 = Xn, mn, un, tn, pn, e2
        if it % 20 == 0 or it == Ns - 1: rec.setdefault('even', []).append(even(X, m, pose))
        if log and it % log == 0: print(it, np.round(pose, 4), np.round(tw, 5), 'E/E0 %.6f up %.1e gain %.1e led %.1e' % (e2 / E0, rec['up'][-1] / E0, rec['gain'][-1] / E0, max(rec['led'][-1])), 'stray', rec['stray'][-1], round(time.time() - t0, 1), flush=True)
        if not np.isfinite(e2) or (wall and min(pose[0], pose[1], 1 - pose[0], 1 - pose[1]) < max(a, b) + .02): rec['stopped'] = it; break
        if time.time() - t0 > budget: rec['stopped'] = 'budget'; break
    rec.update(rule='LM', n=n, spt=spt, a=a, b=b, mu=mu, rhob=rhob, V=V, pin=pin, th=th, keep=keep, ng=ng, be=be, vort=vort, uni=uni, plant=plant, close=close, wall=wall, seconds=round(time.time() - t0, 1)); return rec


def summ(r):
    E0 = r['E0']; u = np.array(r['up']) / E0; g = np.array(r['gain']) / E0; w = np.array(r['U'])[:, 2]; P = np.array(r['mom']); P0 = np.array(r['P0']); d2 = np.sort(np.abs(np.diff(w, 2)) * r['spt'])
    return dict(spin=w[-1], E=r['E'][-1] / E0, steps=len(u), up=int((u > 1e-11).sum()), big=u.max(), gains=int((g > 1e-11).sum()), gbig=g.max(), gsum=g[g > 0].sum(), rloss=g.sum(), visc=sum(r['visc']) / E0, led=float(np.max(r['led'])), dP=float(np.abs(P - P0).max()), stray=max(r['stray']), kick=d2[-1] if len(d2) else 0., kick5=d2[-5] if len(d2) > 5 else 0., res=r['res'])


def parse(z):
    kw = {}
    for q in z.split(): k, v = q.split('='); kw[k] = v if k == 'rule' else (int(v) if k in ('n', 'spt', 'log', 'steps', 'pin', 'keep', 'close', 'wall', 'rst', 'ng', 'be', 'uni', 'plant') else float(v))
    return kw


if __name__ == '__main__':
    out = []
    for z in ' '.join(sys.argv[2:]).split(','):
        r = run(**parse(z)); q = summ(r); r['s'] = {k: float(v) for k, v in q.items()}; out.append(r); print(z, {k: (int(v) if isinstance(v, (int, np.integer)) else float('%.6g' % v)) for k, v in q.items()}, r['seconds'], 's', r.get('stopped', ''), flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
