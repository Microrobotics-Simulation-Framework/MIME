"""worst gain of the reset over all fields: largest eigenvalue of (pushed mass, new mass [+ (1 - th) dt K]) under the rows, by power steps. 1 = no gain possible.
python amp.py sub angle0 count [mu] : ellipse .22 x .09 (or V given), old pieces turned with the body (turn fading to 0 at .45), landing at angle0 + k * .0123"""
import sys, numpy as np, scipy.sparse as sp
from fp import L, pieces, area, atq, clip, WQ
sub, a0, cnt = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); a, b, rh, mu, dt = .22, .09, 10., float(sys.argv[4]) if len(sys.argv) > 4 else 1e-4, 2 * np.pi / 60; s = L(24, a, b, mu=mu, rhob=rh); body = rh * np.pi * a * b * np.array([1, 1, (a * a + b * b) / 4]); dth = .0869
for k in range(cnt):
    pn = np.array([.52, .47, a0 + k * .0123]); p0 = pn - [0, 0, dth]; T, _ = pieces(s, p0, sub); m = area(T); r = T - pn[:2]; R = np.sqrt((r ** 2).sum(2)); f = np.clip((.45 - R) / .2, 0, 1); f = f * f * (3 - 2 * f) * dth
    c, z = np.cos(f), np.sin(f); Ty = pn[:2] + np.stack([c * r[:, :, 0] - z * r[:, :, 1], z * r[:, :, 0] + c * r[:, :, 1]], 2)
    B, own, sh = clip(Ty, s.h); w = np.outer(m[own] * sh, WQ).ravel(); E = s.at(atq(Ty, B, own), pn); D = np.zeros(s.nd); D[-3:] = body; My = E[0].T @ sp.diags(w) @ E[0] + E[1].T @ sp.diags(w) @ E[1] + sp.diags(D)
    Tn, cl = pieces(s, pn, sub); X = atq(Tn); cc = np.repeat(cl, len(WQ), 0); En = s.ops(X, cc[:, 0], cc[:, 1], pn, grad=False)[0]; Mn = s.mass(En, np.outer(area(Tn), WQ).ravel(), body); Sn = s.build(pn, pn); out = []
    for th in (1., .9, .8):
        F = s.saddle(Mn + (1 - th) * dt * Sn['K'], Sn['B'], np.zeros(2)); x = np.random.default_rng(1).normal(size=s.nd); x = F(Mn @ x, True)[0] if 0 else F(My @ x)[0]
        for _ in range(60): y = F(My @ x)[0]; lam = float(x @ My @ y) / float(x @ My @ x); x = y / np.sqrt(float(y @ My @ y))
        top = np.argsort(-np.abs(x))[:1]; out.append((lam, s.last))
    print(sub, round(pn[2], 5), 'area ratio %.6f' % (area(Tn).sum() / m.sum()), ' '.join('th %.1f gain %.4g res %.0e' % (t, *o) for t, o in zip((1., .9, .8), out)), flush=True)
