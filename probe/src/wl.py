"""All smooth scalars of cell size solved exactly: how many slow members are left, and where they sit"""
import numpy as np, scipy.sparse as sp, json, sys, time
import sm, ml, sc
def go(n, ang, o=.137, w=3, p=3, qf=5):
    t = time.time(); R = sm.Room(2, n, o, None, 'harm', ang); F = ml.Fun(2, 'E', p, n); fac = []; K, f, ix = ml.assemble(R, F, 5, 0, fac); K = K.tocsr(); nb = 2
    T, SQ, FQ = sc.copies(R, F, ix, 5, qf, 0); T = T[:, :len(SQ)].toarray(); K = K.toarray(); dg = np.diag(K); on = dg > 0; s = np.where(on, np.sqrt(np.where(on, dg, 1)), 1)
    N = len(K); A = np.zeros((0, N)); Rf = np.zeros((0, N)); rows = []
    for C, a in fac:  # factor of the matrix, by repeated triangular reduction: values of size 1e-16 of the largest stay right
        id_ = np.concatenate([ix[tuple(c)] * nb + np.arange(nb) for c in C]); z = np.zeros((a.shape[0], N)); z[:, id_] = a / s[id_]; rows.append(z)
        if sum(map(len, rows)) > 3 * N: Rf = np.linalg.qr(np.concatenate([Rf] + rows), 'r'); rows = []
    Rf = np.linalg.qr(np.concatenate([Rf] + rows), 'r'); cols = [c for c in ix for _ in range(2)]
    B = np.zeros((N, N)); Ks = sp.csr_matrix(K); fine = ml.Level(Ks, None, cols, w=w)
    def addl(L):
        for i, q in zip(L.idx, L.inv):
            k = i < N; B[np.ix_(i[k], i[k])] += q[np.ix_(k, k)]
    addl(fine); G, co = ml.transfer(F, ix, (2, 2)); G = G.toarray(); g = G @ sm.factor(Rf @ (G * s[:, None]), 1e-8); B += g @ g.T
    B0 = B.copy(); g = T @ sm.factor(Rf @ (T * s[:, None]), 1e-8); B = B + g @ g.T; out = {}
    U, e, V = np.linalg.svd(Rf); k = e > 1e-9 * e[0]; Lr = U[:, k] * e[k] @ V[k]; Uk = U[:, k]
    inv = list(ix); c, q = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang)); xy = np.array([[z[0] + 2, z[1] + 2] for z in inv]) - o - n / 2; y = np.stack([c * xy[:, 0] + q * xy[:, 1], -q * xy[:, 0] + c * xy[:, 1]], 1); dw = n / 2 - abs(y).max(1); cor = n / 2 - abs(y).min(1)
    for nm, M in (('levels', B0), ('exact', B)):
        W = Uk.T @ (Lr * s @ M @ (Lr * s).T) @ Uk; v, X = np.linalg.eigh(W); X = Uk @ X; wall = []; corner = []
        for j in range(4):
            x = V[k].T @ ((U[:, k].T @ X[:, j]) / e[k]); a = (x.reshape(-1, 2)**2).sum(1); a /= a.sum(); wall.append(round(float(a[dw < 2].sum()), 2)); corner.append(round(float(a[(dw < 2) & (cor < 3)].sum()), 2))
        out[nm] = dict(lo=[float('%.3g' % z) for z in v[:10]], under=[int((v < z).sum()) for z in (.02, .05, .1, .2, .4)], hi=round(float(v[-1]), 1), wall=wall, corner=corner)
    print(json.dumps(dict(wl=1, n=n, ang=ang, w=w, p=p, rank=int(k.sum()), dof=int(on.sum()), t=round(time.time() - t), **out)), flush=True)
if __name__ == '__main__':
    a = dict(x.split('=') for x in sys.argv[1:])
    for n in a.pop('n').split(','): go(int(n), float(a.get('ang', 0)), float(a.get('o', .137)), int(a.get('w', 3)), int(a.get('p', 3)), 5)
