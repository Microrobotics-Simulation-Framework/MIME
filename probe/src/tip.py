"""own step finder: python tip.py SCENE S0 S1 H A 'opts' ... : least energies (3 motions, old flow a swirl as a fourth) at 25 places; the 3 worst kinks zoomed by quarters to a move of 1e-7: what is left of the largest change"""
import sys, numpy as np, vform, iface, geo, scenes
from run import opt
b = iface.box
def sc(n, s):
    if n == 'tip': return [b((4.3+.013, 3.1+s), .05, 2.2, .05)]                  # upright plate, tips cross lattice lines
    if n == 'tipx': return [b((4.3+s, 3.1), .05, 2.2, .3)]
    if n == 'floor': return [b((4.3, 1.1+s), .05, 2.2, 0.)]                   # tip closes on the floor (s = gap)
    if n == 'over': return [b((4.3+s, .4), 2.4, .05, .1)]
    if n == 'rise': return [b((4.3, .2+s), 2.4, .05, .03)]
    if n == 'pair': return [b((4.3+s, 3.1), 2.4, .05, .1), b((4.5, 3.5), 2.4, .05, .05, 1)]
if __name__ == '__main__':
    n, s0, s1, h, a = sys.argv[1], *map(float, sys.argv[2:6])
    for q in sys.argv[6:]:
        opt(q); C = {}; rmax = [0.]
        def y(s):
            if s not in C:
                S = sc(n, s); m = 3*len(S); po = vform.Pose(iface.scene('t', 't', geo.ROOM, S), np.zeros((len(S), 3)), h, scenes.OFF, a, scenes.swirl if a else None); U = np.zeros((m, m+(a > 0))); U[:, :m] = np.eye(m); C[s] = np.log(po.solve(U, m if a else None)); rmax[0] = max(rmax[0], max(p.res for p in po.sp))
            return C[s]
        x = np.linspace(s0, s1, 25); Y = np.array([y(v) for v in x]); D = np.diff(Y, axis=0); dev = abs(D[1:-1]-(D[2:]+D[:-2])/2).max(1); o = []
        for i in np.argsort(-dev)+1:
            if all(abs(i-j) > 1 for j in o): o.append(int(i))
            if len(o) == 3: break
        print(n, 'h', h, 'a %g' % a, q, '| spread by column %s' % np.round(100*(np.exp(Y.max(0)-Y.min(0))-1), 1), 'largest kink %.0e' % dev.max(), 'res %.0e' % rmax[0], end=' ')
        for i in o:
            p, m = x[i], x[1]-x[0]; tr = []
            while m > 1e-7: m /= 4; g = [p+j*m for j in range(5)]; d = abs(np.diff([y(v) for v in g], axis=0)).max(1); j = int(np.argmax(d)); p = g[j]; tr.append(d[j])
            print('| %.5f:' % p, ' '.join('%.0e' % t for t in (tr[1], tr[4], tr[7], tr[-1])), end=' ')
        print(flush=True)
