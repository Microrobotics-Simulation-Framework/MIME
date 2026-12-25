"""Flight-kick-flight step rule on small straight pieces (2-D cut-cell rig cut2d.py, unchanged). Rule FP.
The old fluid is cut into triangles that meet the body's outline and the lattice lines; on each one velocity is linear (its nearest linear field).
 0 pieces  p0 = nearest linear field of u0 on every triangle
 1 flight  corners by dt/2 p0 (a triangle with linear velocity stays a triangle); the body by dt/2 of its twist
 2 kick    one symmetric solve in the space of the half pose with the triangles' own mass; every triangle: p1 = 2 (nearest linear field of vh) - p0
 3 flight  corners by dt/2 p1; the body the same
 4 reset   u1 = the M-nearest field of the new space with rows; the load is integrated on the flown triangles cut exactly by the lattice lines
options: sub (sub-squares a cell side), th (share of the viscosity in the kick), close=1 (reset's energy put at its bound along a direction orthogonal to rigid motions)
python fp.py OUT key=value ... , key=value ...
"""
import numpy as np, scipy.sparse as sp, sys, json, time, gzip, numba as nb
from lm import L, vload
# 12-point rule, degree 6
_a, _b, _c, _d = .249286745170910, .063089014491502, .310352451033785, .053145049844816
LQ = [[1 - 2 * _a, _a, _a], [_a, 1 - 2 * _a, _a], [_a, _a, 1 - 2 * _a], [1 - 2 * _b, _b, _b], [_b, 1 - 2 * _b, _b], [_b, _b, 1 - 2 * _b]]; _e = 1 - _c - _d
LQ += [[_c, _d, _e], [_d, _c, _e], [_c, _e, _d], [_d, _e, _c], [_e, _c, _d], [_e, _d, _c]]; LQ = np.array(LQ); WQ = np.r_[np.full(3, .116786275726379), np.full(3, .050844906370207), np.full(6, .082851075618374)]; WQ = WQ / WQ.sum()
ML = (np.ones((3, 3)) + np.eye(3)) / 12; PQ = np.linalg.solve((LQ * WQ[:, None]).T @ LQ, (LQ * WQ[:, None]).T)      # values at the points -> corner values of the nearest linear field


@nb.njit(cache=False)
def clip(T, h):
    """triangles cut by the lattice lines: sub-triangles (barycentric corners in the parent), parent, share of the parent's area"""
    nt = len(T); B = np.empty((40 * nt + 1000, 3, 3)); own = np.empty(len(B), np.int64); sh = np.empty(len(B)); n = 0
    P = np.empty((24, 5)); Q = np.empty((24, 5)); R = np.empty((24, 5))
    for t in range(nt):
        x = T[t]; lo0 = int(np.floor(x[:, 0].min() / h)); hi0 = int(np.floor(x[:, 0].max() / h)); 
        for i in range(lo0, hi0 + 1):
            k = 3
            for a in range(3):
                P[a, 0] = x[a, 0]; P[a, 1] = x[a, 1]; P[a, 2:] = 0.; P[a, 2 + a] = 1.
            for sg, line in ((1., i * h), (-1., (i + 1) * h)):
                m = 0
                for a in range(k):
                    b = (a + 1) % k; da = sg * (P[a, 0] - line); db = sg * (P[b, 0] - line)
                    if da >= 0: Q[m] = P[a]; m += 1
                    if (da >= 0) != (db >= 0): Q[m] = P[a] + (P[b] - P[a]) * (da / (da - db)); m += 1
                k = m; P[:k] = Q[:k]
                if k < 3: break
            if k < 3: continue
            lo1 = int(np.floor(P[:k, 1].min() / h)); hi1 = int(np.floor(P[:k, 1].max() / h))
            for j in range(lo1, hi1 + 1):
                kk = k; R[:k] = P[:k]
                for sg, line in ((1., j * h), (-1., (j + 1) * h)):
                    m = 0
                    for a in range(kk):
                        b = (a + 1) % kk; da = sg * (R[a, 1] - line); db = sg * (R[b, 1] - line)
                        if da >= 0: Q[m] = R[a]; m += 1
                        if (da >= 0) != (db >= 0): Q[m] = R[a] + (R[b] - R[a]) * (da / (da - db)); m += 1
                    kk = m; R[:kk] = Q[:kk]
                    if kk < 3: break
                for a in range(1, kk - 1):
                    if n >= len(B): return B[:n], own[:n], sh[:n]
                    B[n, 0] = R[0, 2:]; B[n, 1] = R[a, 2:]; B[n, 2] = R[a + 1, 2:]
                    d = B[n]; s = d[0, 0] * (d[1, 1] * d[2, 2] - d[1, 2] * d[2, 1]) - d[0, 1] * (d[1, 0] * d[2, 2] - d[1, 2] * d[2, 0]) + d[0, 2] * (d[1, 0] * d[2, 1] - d[1, 1] * d[2, 0])
                    if s > 1e-15: own[n] = t; sh[n] = s; n += 1
    return B[:n], own[:n], sh[:n]


def area(T): a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; return .5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def pieces(s, pose, sub):
    """triangles of the fluid (corners, cell)"""
    N = s.n * sub; g = np.arange(N + 1) * s.L / N; I, J = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); I, J = I.ravel(), J.ravel(); c = lambda a, b: np.c_[g[I + a], g[J + b]]
    T = np.concatenate([np.stack([c(0, 0), c(1, 0), c(1, 1)], 1), np.stack([c(0, 0), c(1, 1), c(0, 1)], 1)]); cell = np.tile(np.c_[I // sub, J // sub], (2, 1)); f = s.sb(T.reshape(-1, 2), pose)[0].reshape(-1, 3)
    n_in = (f < 0).sum(1); out = [T[n_in == 0]]; cl = [cell[n_in == 0]]; A = s.amat(pose)
    def cut(P, Q):                                                                    # where segment P (out) to Q (in) meets the outline
        p, d = P - pose[:2], Q - P; a = np.einsum('ni,ij,nj->n', d, A, d); b = np.einsum('ni,ij,nj->n', p, A, d); c0 = np.einsum('ni,ij,nj->n', p, A, p) - 1; t = (-b - np.sqrt(np.maximum(b * b - a * c0, 0))) / a; return P + np.clip(t, 0, 1)[:, None] * d
    for k in range(3):
        q = np.roll(T, -k, 1); fq = np.roll(f, -k, 1)
        m = (n_in == 2) & (fq[:, 0] >= 0)
        if m.any(): P = q[m]; out.append(np.stack([P[:, 0], cut(P[:, 0], P[:, 1]), cut(P[:, 0], P[:, 2])], 1)); cl.append(cell[m])
        m = (n_in == 1) & (fq[:, 0] < 0)
        if m.any(): P = q[m]; a, b = cut(P[:, 1], P[:, 0]), cut(P[:, 2], P[:, 0]); out += [np.stack([a, P[:, 1], P[:, 2]], 1), np.stack([a, P[:, 2], b], 1)]; cl += [cell[m], cell[m]]
    T = np.concatenate(out); cl = np.concatenate(cl); k = area(T) > 1e-16; return T[k], cl[k]


def atq(T, B=None, own=None):
    if B is None: return np.einsum('qa,tax->tqx', LQ, T).reshape(-1, 2)
    return np.einsum('qa,nab,nbx->nqx', LQ, B, T[own]).reshape(-1, 2)


def lin(E, nt): return sp.kron(sp.eye(nt), sp.csr_matrix(PQ), format='csr') @ E              # rows: corner values of the nearest linear field


def run(n=24, spt=60, turns=1., a=.12, b=.12, mu=7e-4, rhob=5., V=0., ang=.7, x0=.52, y0=.47, th0=.3, pin=1, w0=1., th=1., sub=2, close=0, wall=1, steps=0, log=0, budget=3000., vort=0.):
    s = L(n, a, b, mu=mu, rhob=rhob); s.wall = wall; dt = 2 * np.pi / spt; Ns = steps or int(round(turns * spt)); pose = np.array([x0, y0, th0]); nd = s.nd; t0 = time.time()
    body = rhob * np.pi * a * b * np.array([1., 1., (a * a + b * b) / 4]); U0 = np.array([V * np.cos(ang), V * np.sin(ang), w0]); fix = U0[:2].copy() if pin else None; bm = lambda p, t: np.array([body[0] * t[0], body[0] * t[1], body[0] * (p[0] * t[1] - p[1] * t[0]) + body[2] * t[2]])
    def new(pose):
        T, cl = pieces(s, pose, sub); m = area(T); X = atq(T); c = np.repeat(cl, len(WQ), 0); E, _, _ = s.ops(X, c[:, 0], c[:, 1], pose, grad=False); W = np.outer(m, WQ).ravel(); return T, m, X, W, E, s.mass(E, W, body)
    en = lambda m, p, t: .5 * float(np.einsum('t,tax,ab,tbx->', m, p, ML, p)) + .5 * float(body @ t ** 2)
    def mom(T, m, p, t, ps): q = np.einsum('t,tax,ab,tby->xy', m, T, ML, p); l = np.einsum('t,tax->x', m, p) / 3; return np.r_[l, q[0, 1] - q[1, 0]] + bm(ps, t)
    T, m, X, W, E, M = new(pose); S = s.build(pose, pose); a0 = np.zeros(nd); a0[-3:] = U0; u, _ = s.saddle(M, S['B'], fix)(M @ a0 if not vort else vload(E, X, W, body, pose, vort)); tw = u[-3:].copy(); nt = len(T); e0 = E0 = .5 * float(u @ M @ u)
    vals = lambda E, u, nt: np.stack([lin(E[0], nt) @ u, lin(E[1], nt) @ u], 1).reshape(nt, 3, 2); p0 = vals(E, u, nt)
    rec = dict(U=[], E=[], up=[], gain=[], lp=[], visc=[], W=[], mom=[], led=[], J=[], turn=[], pose=[], E0=E0, res=0., P0=mom(T, m, p0, tw, pose).tolist())
    for it in range(Ns):
        nt = len(T); elp = en(m, p0, tw); Pa = mom(T, m, p0, tw, pose); Th = T + dt / 2 * p0; ph = pose + dt / 2 * tw; Sh = s.build(ph, ph); Eh = s.at(atq(Th), ph); G = [lin(e, nt) for e in Eh]; Mm = sp.kron(sp.diags(m), sp.csr_matrix(ML), format='csr')
        Mh = (G[0].T @ Mm @ G[0] + G[1].T @ Mm @ G[1]).tolil(); Mh[nd - 3:, nd - 3:] = Mh[nd - 3:, nd - 3:].toarray() + np.diag(body); Mh = Mh.tocsr(); lo = G[0].T @ (Mm @ p0[:, :, 0].ravel()) + G[1].T @ (Mm @ p0[:, :, 1].ravel()); lo[-3:] += body * tw
        vh, r = s.saddle(2 / dt * Mh + th * Sh['K'], Sh['B'], fix)(2 / dt * lo); W1 = dt * float(r[-3:-1] @ fix) if pin else 0.; rec['res'] = max(rec['res'], s.last); pv = np.stack([G[0] @ vh, G[1] @ vh], 1).reshape(nt, 3, 2); p1 = 2 * pv - p0; t1 = 2 * vh[-3:] - tw
        Ty = Th + dt / 2 * p1; pn = ph + dt / 2 * t1; dis = dt * th * float(vh @ Sh['K'] @ vh); e1 = en(m, p1, t1); led = mom(Ty, m, p1, t1, pn) - Pa - (mom(Th, m, p1, t1, ph) - mom(Th, m, p0, tw, ph))
        B, own, sh = clip(Ty, s.h); w2 = np.outer(m[own] * sh, WQ).ravel(); vv = np.einsum('qa,nab,nbx->nqx', LQ, B, p1[own]).reshape(-1, 2); Ey = s.at(atq(Ty, B, own), pn); l1 = Ey[0].T @ (w2 * vv[:, 0]) + Ey[1].T @ (w2 * vv[:, 1]); l1[-3:] += body * t1
        Tn, mn, Xn, Wn, En, M1 = new(pn); Sn = s.build(pn, pn); f = s.saddle(M1 + (1 - th) * dt * Sn['K'] if th < 1 else M1, Sn['B'], fix); u, r = f(l1); W2 = float(r[-3:-1] @ fix) if pin else 0.; rec['res'] = max(rec['res'], s.last); eu = .5 * float(u @ M1 @ u); raw = eu - e1 - W2
        if close:
            fm = s.saddle(M1, Sn['B'], fix) if th < 1 else f; g, _ = fm(M1 @ u, True); S3 = []
            for k in range(3):
                F = [np.full(len(Wn), float(k == 0)), np.full(len(Wn), float(k == 1))]
                if k == 2: F = [-(Xn[:, 1] - pn[1]), Xn[:, 0] - pn[0]]
                l = En[0].T @ (Wn * F[0]) + En[1].T @ (Wn * F[1]); l[-3 + k] += body[k]; S3.append(fm(l, True)[0])
            S3 = np.array(S3).T
            if pin: S3 = S3[:, [k for k in range(3) if S3[:, k] @ (M1 @ S3[:, k]) > 1e-20]]
            z = g - S3 @ np.linalg.solve(S3.T @ (M1 @ S3), S3.T @ (M1 @ g)); zz = float(z @ (M1 @ z)); dv = (1 - th) * dt * float(u @ Sn['K'] @ u); q = 1 - 2 * (raw + dv) / zz; ga = np.sqrt(max(q, 0.)); rec.setdefault('gam', []).append(float(ga)); u = u - (1 - ga) * z; eu = .5 * float(u @ M1 @ u)
        J = area(Ty) / m; rec['J'].append([float(np.sqrt((m * (J - 1) ** 2).sum() / m.sum())), float(J.min()), float(J.max())]); rec['turn'].append(int((J <= 0).sum()))
        T, m, E, tw, pose = Tn, mn, En, u[-3:].copy(), pn; p0 = vals(E, u, len(T)); Pn = mom(T, m, p0, tw, pose)
        rec['E'].append(eu); rec['up'].append(eu - e0 - W1 - W2); rec['gain'].append(raw); rec['lp'].append(e0 - elp); rec['visc'].append(dis); rec['W'].append(W1 + W2); rec['mom'].append(Pn.tolist()); rec['led'].append(np.abs(led).tolist()); rec['U'].append(tw.tolist()); rec['pose'].append(pose.tolist()); e0 = eu
        if log and it % log == 0: print(it, np.round(pose, 4), np.round(tw, 5), 'E/E0 %.6f up %.1e reset %.1e linear %.1e led %.1e J %.1e %.3f %.3f' % (eu / E0, rec['up'][-1] / E0, raw / E0, rec['lp'][-1] / E0, max(rec['led'][-1]), *rec['J'][-1]), 'nt', nt, len(B), round(time.time() - t0, 1), flush=True)
        if not np.isfinite(eu) or (wall and min(pose[0], pose[1], 1 - pose[0], 1 - pose[1]) < max(a, b) + .02): rec['stopped'] = it; break
        if time.time() - t0 > budget: rec['stopped'] = 'budget'; break
    rec.update(rule='FP', n=n, spt=spt, a=a, b=b, mu=mu, rhob=rhob, V=V, pin=pin, th=th, sub=sub, close=close, wall=wall, vort=vort, seconds=round(time.time() - t0, 1)); return rec


def summ(r):
    E0 = r['E0']; u = np.array(r['up']) / E0; g = np.array(r['gain']) / E0; w = np.array(r['U'])[:, 2]; P = np.array(r['mom']); d2 = np.sort(np.abs(np.diff(w, 2)) * r['spt'])
    return dict(spin=w[-1], E=r['E'][-1] / E0, steps=len(u), up=int((u > 1e-11).sum()), big=u.max(), gains=int((g > 1e-11).sum()), gbig=g.max(), gsum=g[g > 0].sum(), rloss=g.sum(), lloss=sum(r['lp']) / E0, visc=sum(r['visc']) / E0, led=float(np.max(r['led'])), dP=float(np.abs(P - np.array(r['P0'])).max()), Jrms=max(q[0] for q in r['J']), Jmin=min(q[1] for q in r['J']), kick5=d2[-5] if len(d2) > 5 else 0., res=r['res'])


if __name__ == '__main__':
    out = []
    for z in ' '.join(sys.argv[2:]).split(','):
        kw = {}
        for q in z.split(): k, v = q.split('='); kw[k] = int(v) if k in ('n', 'spt', 'log', 'steps', 'pin', 'sub', 'close', 'wall') else float(v)
        r = run(**kw); q = summ(r); r['s'] = {k: float(v) for k, v in q.items()}; out.append(r); print(z, {k: (int(v) if isinstance(v, (int, np.integer)) else float('%.6g' % v)) for k, v in q.items()}, r['seconds'], 's', r.get('stopped', ''), flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
