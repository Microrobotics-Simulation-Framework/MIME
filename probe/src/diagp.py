"""which pieces miss energy: each piece of every set read with its own and with more points. python diagp.py SCENE n=6 load=0"""
import sys, lay, soft3 as s3, scene3 as sc, numpy as np
from scipy.spatial.transform import Rotation
a = dict(v.split('=', 1) for v in sys.argv[2:]); S = sc.get(sys.argv[1]); m = lay.Model(S, near='auto', lay=(1,), wall=False); n = int(a.get('n', 5)); m.fade = float(a.get('fade', .25)); m.rich = eval(a.get('rich', '(0.,1.5)')); lay.WAY.update(eval(a.get('way', '{}'))); m.build(n, n); m.solve(); d = np.sqrt(np.diag(m.C)); W = lay.WAY; print(sys.argv[1:], 'points', m.npt, 'C', np.diag(m.C)); nl = len(d)
def each(lo, hi, c, own):                          # energy of each load in each piece
    E = np.zeros((len(lo), nl)); F = np.zeros(len(lo), int)
    for v in np.unique(c, axis=0):
        i = np.flatnonzero((c == v).all(1)); g = [s3.gauss(u) for u in v]; g3 = np.stack(np.meshgrid(*[q[0] for q in g], indexing='ij'), -1).reshape(-1, 3); w3 = np.einsum('i,j,k->ijk', *[q[1] for q in g]).ravel()
        for r in np.array_split(i, max(1, len(i) * len(w3) // 20000)):
            X = lo[r][:, None] + (hi - lo)[r][:, None] * g3; w = np.prod((hi - lo)[r], 1)[:, None] * w3; lab = np.zeros(len(r), int)
            if own: b = m.bd[own - 1]; x, *_, det, J, M = b.fwd(X.reshape(-1, 3)); x = x.reshape(X.shape); w = w * det.reshape(w.shape); lab = own * (np.abs((lo[r] + hi[r]) / 2) < b.h).all(1)
            else: x = X
            D, H, V = m.fields(x, W); w = w * (H[own - 1] * V[own - 1] if own else 1 - sum(u * q for u, q in zip(H, V))); w = np.where(w > 1e-15, w, 0) * (1 + m.mir)
            for e, p in enumerate(r):
                k = w[e] > 0
                if not k.any(): continue
                Y, P, Q, dP, phi = m.factors(x[e][k]); bx = np.zeros((len(m.F), 3, 3, 2), np.int64); f = s3.boxes(Y, phi, m.kn, m.nk, m.fb, bx); I = np.empty(f, np.int64); s3.columns(bx, m.off, m.shp, I); B = np.empty((6 * k.sum(), f)); wv = np.sqrt(w[e][k]); s3.rows(Y, phi, m.kn, m.nk, m.fb, bx, P, Q, dP, wv * np.sqrt(m.mu[lab[e]]), wv, 6, B); E[p] = ((B @ m.c[I]) ** 2).sum(0) / d**2; F[p] = f
    return E, F
T = 0
for own, (lo, hi, ch) in enumerate(m.layout()):
    c = np.maximum(n - (ch < .3).astype(int) - (ch < .06), m.least); c = m.enough(c, n, own); E1, F = each(lo, hi, c, own); E2, _ = each(lo, hi, c + 3, own); D = E2 - E1; T = T + D.sum(0); f, q = m.far[tuple(W.values()), own]; print('set', own, 'missed, %', np.round(100 * D.sum(0), 2), 'of', np.round(100 * E2.sum(0), 1)); k = np.abs(D).max(1)
    for p in np.argsort(-k)[:14]:
        j = np.abs(D[p]).argmax(); print('  load %d missed %.2f of %.2f lo' % (j, 100 * D[p, j], 100 * E2[p, j]), np.round(lo[p], 4), 'size', np.round(hi[p] - lo[p], 4), 'ch', np.round(ch[p], 2), 'knots', np.round(q[p], 1), 'n', c[p], 'f', F[p])
print('all missed', np.round(100 * T, 2))
