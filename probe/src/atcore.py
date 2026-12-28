"""python atcore.py scene.. : the rule's ceiling beside the truth: speed on the outlines tied to nodes along them, all else the best flow"""
import sys, time, json, numpy as np, mscene as ms, atfem as af, atscene
def runs(sc):
    """whole closed outline of each soft body, cut where another body or the wall meets it"""
    import math; from atgeo import segd
    B = [np.array(b['poly']) for b in sc['bodies']]; R = np.array(sc['room']); out = []; seen = set()
    V, E = af.pslg([R]+B); nb = {}; own = {}
    for k, P in enumerate([R]+B):
        for i, j in E:
            if segd(V[[i, j], :], P).max() < 1e-9 and segd(((V[i]+V[j])/2)[None], P)[0] < 1e-9: own.setdefault((i, j), []).append(k)
    for e in own: nb.setdefault(e[0], []).append(e[1]); nb.setdefault(e[1], []).append(e[0])
    free = {e for e, o in own.items() if 0 not in o}; key = lambda a, b: (min(a, b), max(a, b)); stop = {v for v in nb if len(nb[v]) > 2}
    def walk(a, b):
        p = [a, b]; free.discard(key(a, b))
        while p[-1] not in stop and p[-1] != p[0]:
            n = [c for c in nb[p[-1]] if key(p[-1], c) in free]
            if not n: break
            free.discard(key(p[-1], n[0])); p.append(n[0])
        return p
    for v in sorted(stop):
        for c in nb[v]:
            if key(v, c) in free: p = walk(v, c); out.append((V[p], False))
    while free: a, b = min(free); p = walk(a, b); out.append((V[p[:-1]], True))
    return out
def main():
    for n in sys.argv[2:]:
        sc, fine = atscene.get(n); fine = fine+[p for b in sc['bodies'] for p in atscene.line(np.array(b['poly']), .05)]; f = af.Fem(sc, float(sys.argv[1]), fine).solve(); T = np.diag(f.Pm).copy(); print(n, len(f.T), 'truth', T.round(6), flush=True)
        for h in (1., .5):
            t = af.trace(f, runs(sc), h); f.solve(tie=t); print('   ceiling h=%g (%d numbers of %d)' % (h, t[1].shape[2], 2*len(t[0])), (100*(np.diag(f.Pm)/T-1)).round(2), '%', flush=True)
if __name__ == '__main__': main()
