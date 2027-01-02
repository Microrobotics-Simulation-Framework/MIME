"""Reads a saved flow without the finite-element package: numpy and scipy only.
from flow import Flow; f = Flow('r_flow.npz'); u = f(xyz)        xyz (n, 3) in the room's frame -> speeds (n, 3)
The mesh covers y >= 0; y < 0 is mirrored here (u_y changes sign). Inside the cube: its speed. Points in no cell (should be none): nearest cell, counted in f.lost, farthest miss in f.miss (reference units)."""
import numpy as np
from scipy.spatial import cKDTree
def mono(kind, r, k):
    x, y, z = np.moveaxis(np.asarray(r, float), -1, 0)
    if kind == 'tet': return np.stack([x ** i * y ** j * z ** l for i in range(k + 1) for j in range(k + 1 - i) for l in range(k + 1 - i - j)], -1)
    return np.stack([x ** i * y ** j * z ** l for i in range(k + 1) for j in range(k + 1 - i) for l in range(k + 1)], -1)
class Flow:
    def __init__(s, fn, keep='u'):
        d = np.load(fn); s.k = int(d['k']); s.t = float(d['t']); s.c = d['c'][0]; s.v = d['v'][0]; s.parts = []; s.lost = 0; s.miss = 0.
        for kind in ('tet', 'prism'):
            if kind + '_x' not in d: continue
            R, X, U = d[kind + '_ref'], d[kind + '_x'].astype(float), d[kind + '_u'].astype(float); cu = np.linalg.solve(mono(kind, R, s.k), np.eye(len(R)))
            g = lambda r: np.stack([np.ones(len(r)), r[:, 0], r[:, 1], r[:, 2]] + ([r[:, 0] * r[:, 2], r[:, 1] * r[:, 2]] if kind == 'prism' else []), -1); cg = np.linalg.pinv(g(R)); G = np.einsum('ij,ejl->eil', cg, X); bend = np.abs(np.einsum('pi,eil->epl', g(R), G) - X).max()
            s.parts.append((kind, G, np.einsum('ij,ejl->eil', cu, U), X.min(1), X.max(1), bend)); 
        s.bend = max(p[5] for p in s.parts)                                            # how far the cells are from straight (nought for cubes)
    def _try(s, kind, G, p):
        r = np.tile([.25, .25, .25] if kind == 'tet' else [1 / 3, 1 / 3, .5], (len(p), 1))
        for _ in range(1 if kind == 'tet' else 12):
            x, y, z = r.T; f = G[:, 0] + G[:, 1] * x[:, None] + G[:, 2] * y[:, None] + G[:, 3] * z[:, None]; J = np.stack([G[:, 1], G[:, 2], G[:, 3]], -1)
            if kind == 'prism': f = f + G[:, 4] * (x * z)[:, None] + G[:, 5] * (y * z)[:, None]; J = np.stack([G[:, 1] + G[:, 4] * z[:, None], G[:, 2] + G[:, 5] * z[:, None], G[:, 3] + G[:, 4] * x[:, None] + G[:, 5] * y[:, None]], -1)
            r = np.clip(r + np.linalg.solve(J, (p - f)[..., None])[..., 0], -5, 5)
        x, y, z = r.T; out = np.maximum.reduce([-x, -y, -z, x + y + z - 1] if kind == 'tet' else [-x, -y, -z, x + y - 1, z - 1]); return r, np.where(np.isfinite(out), out, 9.)
    def __call__(s, xyz):
        p0 = np.atleast_2d(np.asarray(xyz, float)); p = p0.copy(); mir = p[:, 1] < 0; p[:, 1] = np.abs(p[:, 1]); u = np.zeros_like(p); ins = (np.abs(p - s.c) < 1 - 1e-12).all(1); u[ins] = s.v; best = np.where(ins, -1., 9.); pick = {}
        for kind, G, C, lo, hi, _ in s.parts:
            T = cKDTree(.5 * (lo + hi)); rad = .5 * np.linalg.norm(hi - lo, axis=1).max(); todo = np.flatnonzero(best > 1e-9); K = min(40, len(G)); nn = T.query(p[todo], k=K)[1].reshape(len(todo), K)
            def visit(ix, el):
                ok = ((p[ix] >= lo[el] - 1e-7) & (p[ix] <= hi[el] + 1e-7)).all(1) & (best[ix] > 1e-9); ix, el = ix[ok], el[ok]
                if len(ix):
                    r, o = s._try(kind, G[el], p[ix]); w = o < best[ix]; i, e, r = ix[w], el[w], r[w]; best[i] = o[w]; u[i] = np.einsum('nj,njl->nl', mono(kind, np.clip(r, 0, 1), s.k), C[e])
            for j in range(K): visit(todo, nn[:, j])
            for i in np.flatnonzero(best > 1e-9):
                for e in T.query_ball_point(p[i], rad * 1.01): visit(np.array([i]), np.array([e]))
        s.lost = int((best > 1e-6).sum()); s.miss = float(best.max()); u[mir, 1] *= -1; return u

if __name__ == '__main__':                                                                # test: speeds the package itself gave at places the reader has not seen; then the same places shifted by .01 (must be seen)
    import sys; f = Flow(sys.argv[1]); d = np.load(sys.argv[1]); x = np.concatenate([d[a + '_chkx'] for a in ('tet', 'prism') if a + '_chkx' in d]); u = np.concatenate([d[a + '_chku'] for a in ('tet', 'prism') if a + '_chkx' in d])
    print('t', f.t, 'cube at', f.c, 'speed', f.v, 'cells bent by', f.bend, 'points', len(x)); e = np.abs(f(x) - u).max(); print('largest miss', e, 'lost', f.lost, 'miss', f.miss); m = x * [1, -1, 1]; print('mirrored half', np.abs(f(m) - u * [1, -1, 1]).max()); print('control, shifted by .01:', np.abs(f(x + [.01, 0, 0]) - u).max())
    q = np.random.default_rng(1).uniform([-3, -3, 0], [3, 3, 5], (20000, 3)); w = f(q); print('random places in the room: lost', f.lost, 'largest speed', np.abs(w).max()); s_ = np.random.default_rng(2).uniform(-1, 1, (2000, 3)); s_[:, 2] = -1 - 1e-9; w = f(f.c + s_); print('on the under side, speed less the cube speed:', np.abs(w - f.v).max())
