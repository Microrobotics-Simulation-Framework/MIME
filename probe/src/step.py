"""own step finder on the energies: step.py scene g0 g1 a 'arm' ... ; scan 48 places, zoom the 3 worst by quarters to a move of 1e-7; prints what is left of the largest jump, relative"""
import sys; from calm import *; import row
def one(sc, g, a, k):
    row.DIST[0] = 4; P = Pose(scene(sc.split('~')[0], g), np.array([0., 0, 0]), float(k.get('h', 1)), a=a, lo=float(k.get('lo', 1)), hi=float(k.get('hi', 2)), pot=int(k.get('sp', 0)), fac=int(k.get('fac', 0)), nq=int(k.get('nq', 8))); return np.diag(P.solve(np.eye(3)))
if __name__ == '__main__':
    sc, g0, g1, a = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    for q in sys.argv[5:]:
        k = dict(x.split('=') for x in q.split()); C = {}
        def y(g):
            if g not in C: C[g] = np.log(one(sc, g, a, k))
            return C[g]
        n = 48; x = np.linspace(g0, g1, n+1); Y = np.array([y(g) for g in x]); D = np.diff(Y, axis=0); dev = np.abs(D[1:-1]-(D[2:]+D[:-2])/2).max(1); o = []
        for i in np.argsort(-dev)+1:
            if all(abs(i-j) > 1 for j in o): o.append(int(i))
            if len(o) == 3: break
        print(sc, 'a', a, q, '| scan: largest kink %.1e' % dev.max(), end=' ')
        for i in o:
            p, m = x[i], x[1]-x[0]; tr = []
            while m > 1e-7:
                m /= 4; g = [p+j*m for j in range(5)]; d = np.abs(np.diff([y(v) for v in g], axis=0)).max(1); j = int(np.argmax(d)); p = g[j]; tr.append(d[j])
            print('| %.6f:' % p, ' '.join('%.0e' % t for t in (tr[0], tr[3], tr[6], tr[-1])), end=' ')
        print(flush=True)
