"""fanmesh.py: the coat of a box with columns along the faces' normals, a fan of columns round every edge and a bundle round every corner.
One rule: take the corners X of a grid on the coat's outer box (half + c); each has its foot = the nearest point of the body; the column runs from foot to X. Over a face that is the normal; round an edge the feet coincide: a fan; round a corner: a bundle.
na: columns of the fan's right angle (even): 2 = normal, slant, normal. Cells that collapse at the skin lose their double corners."""
import numpy as np
def mesh(b, c, lat, dep, na=2):
    b = np.asarray(b, float); s = np.array([0.]+list(dep))/dep[-1]; nd = len(dep); m = na//2; ta = c*np.tan(np.pi/4*np.arange(1, m+1)/m); G = []
    for d in range(3): h = b[d]; l = [t for t in lat if t < h-1e-9]; G.append(np.array([-h-t for t in ta[::-1]]+[-h]+[-h+t for t in l]+[0.]+[h-t for t in l[::-1]]+[h]+[h+t for t in ta]))
    idx, P, lay = {}, [], []
    def node(X, k):
        f = np.clip(X, -b, b); x = f+s[k]*(X-f); q = tuple(np.round(x, 9)+0.)
        if q not in idx: idx[q] = len(P); P.append(x); lay.append(k)
        return idx[q]
    T = []
    for d in range(3):
        o = [e for e in range(3) if e != d]
        for side in (0, -1):
            for a in range(len(G[o[0]])-1):
                for e in range(len(G[o[1]])-1):
                    for k in range(nd):
                        v = {}
                        for x in (0, 1):
                            for y in (0, 1):
                                for z in (0, 1): X = np.zeros(3); X[d] = G[d][side]; X[o[0]] = G[o[0]][a+x]; X[o[1]] = G[o[1]][e+y]; v[x, y, z] = node(X, k+z)
                        lo = min(v, key=v.get)
                        for ax in range(3):                       # as in form.py: faces without the lowest corner, each cut through its own lowest corner
                            f = [p for p in v if p[ax] != lo[ax]]; w = min(f, key=lambda p: v[p]); opp = tuple(1-w[i] if i != ax else w[i] for i in range(3))
                            for z in f:
                                if z != w and z != opp: t = [v[lo], v[w], v[opp], v[z]]; len(set(t)) == 4 and T.append(t)
    P, lay, T = np.array(P), np.array(lay), np.array(T); X = P[T]; vol = np.linalg.det(X[:, 1:]-X[:, :1])/6; T = T[abs(vol) > 1e-13]; vol = abs(vol); full = 8*(np.prod(b+c)-np.prod(b)); assert abs(vol.sum()/full-1) < 1e-12, vol.sum()/full
    F = np.sort(np.concatenate([T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]), 1); u, n = np.unique(F, axis=0, return_counts=True); Y = P[u[n == 1]]; assert n.max() == 2
    on = lambda h: np.any([(abs(abs(Y[:, :, d])-h[d]) < 1e-9).all(1) for d in range(3)], 0)
    assert (on(b) | on(b+c)).all(), 'a cell face inside the coat has one neighbour only'
    return P, T, lay
if __name__ == '__main__':
    for na in (2, 4):
        for g, (lat, dep) in dict(G2=([.12, .45], [.04, .15, .5]), G3=([.06, .2, .5], [.03, .1, .28, .6]), G5=([.03, .12, .45], [.01, .04, .15, .5])).items(): P, T, l = mesh([1, 1, 1], dep[-1], lat, dep, na); X = P[T]; v = abs(np.linalg.det(X[:, 1:]-X[:, :1])); e = np.max([np.linalg.norm(X[:, i]-X[:, j], axis=1) for i in range(4) for j in range(i)], 0); print(na, g, len(P), len(T), 'flattest (volume / longest^3) %.1e' % (v/e**3).min())
