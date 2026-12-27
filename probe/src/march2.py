"""Dense fluid, no transport term: a box is moved with a given speed across the fixed lattice; implicit steps; force at every step."""
import sys, json, time, math
import numpy as np, scipy.linalg as sl
import lean2, scene
from lean2 import *
def flow_rows(P, mv, h, L, win, th, sf, rad, off, lo, n1, nL, x, y, D=0., p=2):
    """velocity rows (u, v) of every function at points of the scene's frame"""
    c, sn = math.cos(th), math.sin(th); xl = c * x + sn * y + sf[0]; yl = -sn * x + c * y + sf[1]; V = np.concatenate(P); X, Y = xy(x, y); H, chi = factor(P, X, Y, D * h); chi = chi.cut(2); m = len(x); LL = []
    for b in mv:
        X2 = X.cut(2) - P[b + 1].mean(0)[0]; Y2 = Y.cut(2) - P[b + 1].mean(0)[1]; LL += [H[b + 1] * z for z in (Y2, -X2, (X2 * X2 + Y2 * Y2) * -.5)]
    LL += H[1:]; R = [np.arange(2 * m)] * nL; I = [np.full(2 * m, k) for k in range(nL)]; Q = [np.concatenate([D6(z)[2], -D6(z)[1]]) for z in LL]
    for l in range(L + 1):
        z = (chi * window(V, X, Y, rad * h / 2**l) if l and win else chi).c; hl = h / 2**l; i, a0, a1, a2 = spline(xl, hl, p); k, b0, b1, b2 = spline(yl, hl, p); T = lambda a, b: (a[:, None] * b[None]).reshape((p + 1)**2, -1); v = T(a0, b0); e1 = T(a1, b0); e2 = T(a0, b1); x1 = c * e1 - sn * e2; y1 = sn * e1 + c * e2; B = np.concatenate([z[2] * v + z[0] * y1, -(z[1] * v + z[0] * x1)], 1)
        i = i - p - lo[l] + np.arange(p + 1)[:, None]; k = k - p - lo[l] + np.arange(p + 1)[:, None]; idx = (i[:, None] * n1[l] + k[None]).reshape((p + 1)**2, -1); ok = np.broadcast_to(np.repeat(((i >= 0) & (i < n1[l])), p + 1, 0) & np.tile((k >= 0) & (k < n1[l]), (p + 1, 1)) & (np.abs(z).max(0) > 0), idx.shape); ok = np.tile(ok, (1, 2)); ii = np.tile(idx, (1, 2)) + off[l]; r = np.broadcast_to(np.arange(2 * m), ii.shape); R.append(r[ok]); I.append(ii[ok]); Q.append(B[ok])
    return sp.csr_matrix((np.concatenate(Q), (np.concatenate(R), np.concatenate(I))), (2 * m, off[-1]))
def run(out, g=.3, h=1., L=1, win=1, dt=.05, rho=100., steps=40, speed=1., th=25., rad=4., nq=6):
    old = None; F = []; t0 = time.time(); th_ = math.radians(th); sf = np.array((.37, .21)) * h; keep = {}
    pts = zl.points
    def grab(*a): r = pts(*a); keep['p'] = r; return r
    zl.points = grab
    for s in range(steps + 1):
        C0 = scene.rect(0, 7.0, 0, 5.0); B = scene.rect(1.5 + speed * dt * s, 3.1 + speed * dt * s, g, g + 1.3); P = [C0, B]; C = Case('box0', g, h, L, win, th=th, nq=nq, rad=rad, mass=rho / dt, scn=(C0, [B], [0])); xl, yl, W, _ = keep['p']; c, sn = math.cos(th_), math.sin(th_); x = c * (xl - sf[0]) - sn * (yl - sf[1]); y = sn * (xl - sf[0]) + c * (yl - sf[1]); V = P[0:1] + P[1:]; hs = [h / 2**l for l in range(L + 1)]
        lo = [int(np.floor(min(xl.min(), yl.min()) / q)) - 3 for q in hs]; n1 = [int(np.floor(max(xl.max(), yl.max()) / q)) - l + 3 for q, l in zip(hs, lo)]
        geo = (P, [0], h, L, win, th_, sf, rad, C.off, lo, n1, C.nL); now = [flow_rows(*geo, x[q], y[q]) for q in np.array_split(np.arange(len(x)), max(1, len(x) // 8000))]; b = np.zeros(C.K.shape[0]); uo = np.zeros((2, len(x)))
        if old:
            G, co, Bo = old; ins = (x > Bo[0, 0]) & (x < Bo[1, 0]) & (y > Bo[0, 1]) & (y < Bo[2, 1])
            uo[0, ins] = speed; j = np.flatnonzero(~ins)
            for q in np.array_split(j, max(1, len(j) // 8000)): r = flow_rows(*G, x[q], y[q]) @ co; uo[0, q] = r[:len(q)]; uo[1, q] = r[len(q):]
        a = 0
        for M in now: n = M.shape[0] // 2; b += rho / dt * (M.T @ np.concatenate([uo[0, a:a + n] * W[a:a + n], uo[1, a:a + n] * W[a:a + n]])); a += n
        d = C.K.diagonal(); i = np.flatnonzero(C.ok & (d > 1e-24 * d.max())); K = C.K[i][:, i].toarray(); q = 1 / np.sqrt(d[i]); K = K * q * q[:, None]; bb = b[i] * q; U = np.array([speed if s else 0., 0, 0]) / q[:3]; A = K[3:, 3:] + 1e-13 * np.eye(len(i) - 3); z = sl.cho_solve(sl.cho_factor(A, check_finite=False), bb[3:] - K[3:, :3] @ U); co = np.zeros(len(b)); co[i] = q * np.r_[U, z]; F.append(((K[:3] @ np.r_[U, z] - bb[:3]) / q[:3]).tolist()); old = (geo, co, B)
    F = np.array(F); f = F[1:, 0]; k = np.arange(4, len(f) - 2); fit = (-f[k - 2] + 4 * f[k - 1] + 4 * f[k + 1] - f[k + 2]) / 6; r = dict(g=g, h=h, L=L, win=win, dt=dt, rho=rho, n=len(i), F=[float('%.6g' % v) for v in f], lift=[float('%.5g' % v) for v in F[1:, 1]], jump=float('%.3g' % (100 * max(abs(f[k] / fit - 1), default=0))), t=round(time.time() - t0)); open(out, 'a').write(json.dumps(r) + '\n'); print(r, flush=True); zl.points = pts
if __name__ == '__main__': run(sys.argv[1], **{k: float(v) if '.' in v or 'e' in v else int(v) for k, v in (a.split('=') for a in sys.argv[2:])})
