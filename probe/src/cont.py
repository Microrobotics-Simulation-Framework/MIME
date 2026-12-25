"""Continuation of a face velocity into the fluid on a non-convex solid: exact Stokes field (point force inside the solid) as datum on the solid and on the walls.
forms: B one share a face node; A share x value at the nearest face point; T tail one cell wide (control); D fixed band, no lift. python cont.py OUT.json H..."""
import sys, json, numpy as np, scipy.sparse as sp, lat
P0 = np.array([-.35, -.35]); f0 = np.array([1., .4]); 
def ustar(x, c):
    r = x - c - P0; q = (r * r).sum(1); l = np.log(q) / 2; rf = r @ f0; u = (-l[:, None] * f0 + r * (rf / q)[:, None]) / 4 / np.pi
    g = np.zeros((len(x), 2, 2))
    for i in (0, 1):
        for j in (0, 1): g[:, i, j] = (-f0[i] * r[:, j] / q + (i == j) * rf / q + r[:, i] * f0[j] / q - 2 * r[:, i] * r[:, j] * rf / q ** 2) / 4 / np.pi
    return u, g
def shape(name, m):
    if name == 'L': V = np.array([(-.8, -.8), (.8, -.8), (.8, 0), (0, 0), (0, .8), (-.8, .8)])
    else: t = 2 * np.pi * np.arange(48) / 48; return np.stack([np.cos(t), np.sin(t)], 1) * .8 if m <= 0 else np.concatenate([a + (b - a) * np.arange(m)[:, None] / m for a, b in ((np.array([.8 * np.cos(2 * np.pi * i / 48), .8 * np.sin(2 * np.pi * i / 48)]), np.array([.8 * np.cos(2 * np.pi * (i + 1) / 48), .8 * np.sin(2 * np.pi * (i + 1) / 48)])) for i in range(48))])
    return np.concatenate([a + (b - a) * np.arange(k)[:, None] / k for a, b in zip(V, np.roll(V, -1, 0)) for k in [int(round(np.hypot(*(b - a)) * m))]])
def nearest(Z, X):
    A, B = Z, np.roll(Z, -1, 0); d = np.full(len(X), np.inf); P = np.zeros_like(X); t = np.zeros_like(X)
    for a, b in zip(A, B):
        e = b - a; L2 = e @ e; s = (X - a) @ e / L2; q = np.clip(s, 0, 1); p = a + q[:, None] * e; r = np.hypot(*(X - p).T); k = r < d; d[k] = r[k]; P[k] = p[k]; t[k] = np.where(((s > 0) & (s < 1))[:, None], e / np.sqrt(L2), 0)[k]
    return d, P, t
def one(name, h, form, off):
    m = int(round(1 / h)); Z = shape(name, m if name == 'L' else (1 if h > .15 else int(round(.125 / h)))); c = np.array([2., 2.]); f = lat.Fluid(Z + c, (0, 4, 0, 4), h, c=c, off=off, top_open=False, wallhats=True, keep=True); c = c + f.o; X, W = f.X, f.W; Ph, dPh = f.F[0], f.F[1]; nf = f.nf
    q, dq = f.F[2][:, 0], f.F[3][:, 0]; Zb = Z + c; ub = ustar(Zb, c)[0]; cols = []; w = f.g.N[f.g.N[:, 1] == 1]; nw = len(w); i = np.arange(nw); Hw = lat.hats(w, i, (i + 1) % nw, nw, X); uw = ustar(w[:, 2:4], c)[0]; e = np.zeros((len(X), 2)); g = np.zeros((len(X), 2, 2)); nrm = np.zeros((len(X), 2)); gn = np.zeros((len(X), 2, 2)); cen = w[:, 2:4].mean(0)
    Sw = Hw[:, :, 0] / Ph[:, None]; dSw = [(Hw[:, :, k] - Sw * dPh[:, k - 1:k]) / Ph[:, None] for k in (1, 2)]; vn = (w[:, 2:4] - cen)
    e += Sw @ uw; nrm += Sw @ vn
    for k in (0, 1): g[:, :, k] += dSw[k] @ uw; gn[:, :, k] += dSw[k] @ vn
    if form == 'B':
        Sx = f.Lx[:, 3::2]; e += Sx @ ub; g[:, :, 0] += f.G[0][:, 3::2] @ ub; g[:, :, 1] += f.G[1][:, 3::2] @ ub
    else:
        d, P, t = nearest(Zb, X); up, gp = ustar(P, c); dt = np.einsum('nij,nj->ni', gp, t); nd = (X - P) / np.maximum(d, 1e-300)[:, None]
        if form == 'A': s, ds = q, dq
        elif form == 'T': s = np.maximum(0, 1 - d / h); ds = np.where((d < h)[:, None], -nd / h, 0)
        else: z = np.minimum(d / .3, 1); s = (1 - z) ** 2 * (1 + 2 * z); ds = np.where((d < .3)[:, None], (-6 * z * (1 - z) / .3)[:, None] * nd, 0)
        e += s[:, None] * up; g += up[:, :, None] * ds[:, None, :] + s[:, None, None] * dt[:, :, None] * t[:, None, :]
    f.Lx = np.concatenate([f.Lx[:, :3], e[:, :1], nrm[:, :1]], 1); f.Ly = np.concatenate([f.Ly[:, :3], e[:, 1:], nrm[:, 1:]], 1); f.G = [np.concatenate([f.G[j][:, :3], g[:, a, b][:, None], gn[:, a, b][:, None]], 1) for j, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1)))]; f.assemble()
    fx = f.BL[0::3].sum(0); al = -fx[3] / fx[4]; F = f.solve_setup(0., 1.).dtn(); z = np.array([0, 0, 0, 1, al]); R = F[:3] @ z; a = np.zeros(2 * f.n); a[f.i] = -f.sc * (f.Z[:len(f.i)] @ z); A = np.stack([a[:f.n], a[f.n:]], 1)
    o = f.op; gx, gy = np.zeros((len(X), 2)), np.zeros((len(X), 2)); lat.Sp._apply(o.gp, o.dp, o.bp, o.D, o.Gx, A, gx); lat.Sp._apply(o.gp, o.dp, o.bp, o.D, o.Gy, A, gy); us, gs = ustar(X, c); G = np.stack([gx, gy], 2) + np.stack([np.stack([f.G[0] @ z, f.G[1] @ z], 1), np.stack([f.G[2] @ z, f.G[3] @ z], 1)], 1)
    return dict(shape=name, h=h, form=form, force=float(np.hypot(*(R[:2] - f0)) / np.hypot(*f0)), signed=[float(R[0]), float(R[1])], grad=float(np.sqrt((W @ ((G - gs) ** 2).sum((1, 2))) / (W @ (gs ** 2).sum((1, 2))))), wall_fix=float(al), res=f.hist)
if __name__ == '__main__':
    out = []
    for h in sys.argv[2:]:
        for name in ('disc', 'L'):
            for off in ((.21, .37), (.702832, .617203)):
                for form in 'BATD': r = one(name, 1 / float(h), form, off); r['off'] = off; out.append(r); print({k: r[k] for k in ('shape', 'h', 'form', 'force', 'grad', 'wall_fix', 'signed')}, flush=True)
    json.dump(out, open(sys.argv[1], 'w'))
