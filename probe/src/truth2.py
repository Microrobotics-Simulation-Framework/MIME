"""Fitted bricks for one or two bodies turned about any axes, near walls or not: a block grid of 3 x 3 x (3 or 5) big blocks, each a straight-edged hexahedron whose corners are body corners or wall points; the solver is softfe's.
python truth2.py SCENE [sym y or -] [degree:unknowns,..]   files out/T_SCENE_i.npz"""
import sys, os, time, numpy as np, softfe as F, scene3 as sc, fscene
class Hexa(F.Tensor):
    def __init__(s, S, lev, p=2, sym=''):
        room = np.array(S['room']); B = sorted(S['bodies'], key=lambda b: b['c'][2]); order = [b['name'] for b in B]; h0 = np.array(B[0]['half']); c0 = np.array(B[0]['c']); z = [0.]; lows = []
        for b in B:
            v = fscene.pts(b)[:, 2]; m = b['c'][2]; t = b['half'][2]; lo = max(z[-1] + max(.03, min(.4 * (v.min() - z[-1]), 9)) if z[-1] == 0 else z[-1] + max(.05, s_gap(S)), 0); lo = max(lo, m - t if z[-1] == 0 else lo); z += [lo, lo + 2 * t]; lows.append(lo)
        if z[-1] > room[2] - .03: d = z[-1] - room[2] + max(.03, room[2] - fscene.pts(B[-1])[:, 2].max()); z = [0.] + [q - d for q in z[1:]]; lows = [q - d for q in lows]
        fb = []; c = c0.copy(); c[:2] = np.clip(c[:2], h0[:2] + .05, room[:2] - h0[:2] - .05)
        for b, lo in zip(B, lows): fb.append(dict(name=b['name'], kind='box', ratio=b['ratio'], c=[c[0], c[1], lo + b['half'][2]], half=[h0[0], h0[1], b['half'][2]]))
        loads = {}; f = {b['name']: np.array(q['half']) / np.array(b['half']) for b, q in zip(B, fb)}
        for k, L in S['loads'].items(): loads[k] = [dict(q, box=(np.array(q['box']) * f[q['on']]).tolist()) for q in L]
        s.br = [np.array([0, c[a] - h0[a], c[a] + h0[a], room[a]]) for a in range(2)] + [np.array(z + [room[2]])]; s.corners(B, room)
        fl = dict(S, bodies=[next(q for q in fb if q['name'] == b['name']) for b in S['bodies']], loads=loads, opens=[], tilt=0.); super().__init__(fl, lev, p, sym); s.S = dict(S, opens=[]); s.c0 = np.array([c[0], c[1], 0])
    def corners(s, B, room):
        n = [len(b) for b in s.br]; V = np.full((*n, 3), np.nan)
        for q, b in enumerate(B):
            for i in (0, 1):
                for j in (0, 1):
                    for k in (0, 1): V[1 + i, 1 + j, 1 + 2 * q + k] = sc.place(b, (2 * np.array([i, j, k]) - 1) * np.array(b['half']))
        I = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing='ij'), -1).reshape(-1, 3); N = np.array(n) - 1; base = V.copy()
        for i in I:
            j = np.clip(i, 1, N - 1); w = i != j
            if w.any(): V[tuple(i)] = np.where(w, np.where(i == 0, 0, room), base[tuple(j)])
        for a in range(3):                         # wall points along a are pushed apart, the more the farther the wall
            o = [b for b in range(3) if b != a]
            for i in range(n[o[0]]):
                for j in range(n[o[1]]):
                    e = [0, 0, 0]; e[o[0]], e[o[1]] = i, j; wl = [b for b in o if e[b] in (0, N[b])]
                    if not wl: continue
                    ix = [slice(None)] * 3; ix[o[0]], ix[o[1]] = i, j; v = V[tuple(ix)][:, a].copy(); k = np.arange(1, n[a] - 1); f = np.clip(np.array(e), 1, N - 1); D = np.zeros(len(k))
                    for q, m in enumerate(k):
                        g = f.copy(); g[a] = m; D[q] = max(abs(base[tuple(g)][b] - (0 if e[b] == 0 else room[b])) for b in wl)
                    d = min(1., D.min()); u = v[1:-1]; sp = np.maximum(np.diff(u), .55 * d + .02); t = np.r_[0, np.cumsum(sp)]; t += u.mean() - t.mean(); lo, hi = max(min(u.min(), .5), min(.5, u.min() + .5 * d)), min(max(u.max(), room[a] - .5), max(room[a] - .5, u.max() - .5 * d))
                    if t[0] < lo: t += lo - t[0]
                    if t[-1] > hi: t += hi - t[-1]
                    if t[0] < lo: t = lo + (t - t[0]) * (hi - lo) / (t[-1] - t[0])
                    V[tuple(ix)][1:-1, a] = t
        s.V = V
    def map(s, X):
        i = [np.clip(np.searchsorted(s.br[a], X[:, a], side='right') - 1, 0, len(s.br[a]) - 2) for a in range(3)]; t = [(X[:, a] - s.br[a][i[a]]) / np.diff(s.br[a])[i[a]] for a in range(3)]; Y = np.zeros_like(X)
        for q in np.ndindex(2, 2, 2): Y += np.prod([t[a] if q[a] else 1 - t[a] for a in range(3)], 0)[:, None] * s.V[i[0] + q[0], i[1] + q[1], i[2] + q[2]]
        return Y
def s_gap(S): return max(.05, fscene.near(*S['bodies'])) if len(S['bodies']) == 2 else .1
def worst(M):
    """smallest ratio of volume factors over the big blocks' corner points: fold if <= 0"""
    t = np.linspace(0, 1, 5); g = np.stack(np.meshgrid(t, t, t, indexing='ij'), -1).reshape(-1, 3); w = 9; e = 1e-5
    for i in np.ndindex(*[len(b) - 1 for b in M.br]):
        lo = np.array([M.br[a][i[a]] for a in range(3)]); hi = np.array([M.br[a][i[a] + 1] for a in range(3)]); C = np.array([[M.V[i[0] + p, i[1] + q, i[2] + r] for r in (0, 1)] for p in (0, 1) for q in (0, 1)]).reshape(2, 2, 2, 3); f = lambda y: sum(np.prod([y[:, a] if q[a] else 1 - y[:, a] for a in range(3)], 0)[:, None] * C[q] for q in np.ndindex(2, 2, 2)); J = np.stack([(f(g + e * np.eye(3)[a]) - f(g - e * np.eye(3)[a])) / 2 / e for a in range(3)], -1); d = np.linalg.det(J); w = min(w, d.min() / np.abs(d).max())
    return w
if __name__ == '__main__':
    name, axes = sys.argv[1], (sys.argv + ['-'])[2]; S = sc.get(name); al = S['al']; os.makedirs('out', exist_ok=True); P = [(2, 130e3), (2, 300e3), (3, 270e3)] if al < 1000 else [(3, 130e3), (3, 300e3)]
    if len(sys.argv) > 3: P = [(int(q.split(':')[0]), float(q.split(':')[1])) for q in sys.argv[3].split(',')]
    sy = axes.strip('-'); print(name, S.get('info'), [(b['name'], b['ratio']) for b in S['bodies']], 'al', al, flush=True)
    for i, (p, t) in enumerate(P):
        F.MESH.update(first=2.2, slope=2.) if al >= 1000 and not i else F.MESH.update(first=1.2, slope=.9); lo, hi = .15, 4.
        for _ in range(9): m = (lo + hi) / 2; M = Hexa(S, m, p, sy); lo, hi = (m, hi) if 3 * len(M.X) < t else (lo, m)
        M = Hexa(S, lo, p, sy); print(name, i, 'degree', p, 'level %.2f' % lo, 'cells', M.n, 'fold %.3f' % worst(M), flush=True); R = F.run(M); np.savez('out/T_%s_%d.npz' % (name, i), p=p, level=lo, room=R['info'][0, 0], **R); print('C', *('%.6g' % v for v in np.diag(R['C'])), flush=True)
