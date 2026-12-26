"""development scenes with several walls and bodies (references of R5ZFUN's plane set): python hard.py H 'edge:.1,gate:.01' [key=val]"""
import sys, json, time, numpy as np, near, iface, hardsc, vform
REF = {(k, g): np.array(R) for k, g, R in json.load(open('ref_hard.json'))}
def make(kind, g):
    C, S, mv = hardsc.scene(kind, g); sol = [iface.poly(P, mv.index(i) if i in mv else -1) for i, P in enumerate(S)]
    for q, P in zip(sol, S): q['conv'] = parts(np.asarray(P)); q['rim'] = [np.asarray(P).tolist()]; q['ref'] = np.asarray(P).mean(0).tolist()
    lo, hi = C.min(0), C.max(0); return iface.scene(kind, 't', dict(hull=C.tolist(), blocks=[c for c in room_blocks(C)], rooms=[C.tolist()], ends=[]), sol), len(mv)
def parts(P):
    """level cuts through every corner: convex parts of a polygon"""
    if convex(P): return [P.tolist()]
    ys = sorted({round(y, 13) for y in P[:, 1]}); out = []; Q = np.roll(P, -1, 0)
    for a, b in zip(ys[:-1], ys[1:]):
        m = (a+b)/2; x = sorted(((p[0]+(m-p[1])/(q[1]-p[1])*(q[0]-p[0])), p, q) for p, q in zip(P, Q) if (p[1]-m)*(q[1]-m) < 0) if False else sorted([(p[0]+(m-p[1])/(q[1]-p[1])*(q[0]-p[0]), *p, *q) for p, q in zip(P, Q) if (p[1]-m)*(q[1]-m) < 0])
        f = lambda e, y: e[1]+(y-e[2])/(e[4]-e[2])*(e[3]-e[1])
        for l, r in zip(x[::2], x[1::2]): out.append([[f(l, a), a], [f(r, a), a], [f(r, b), b], [f(l, b), b]])
    return out
def convex(P): e = np.roll(P, -1, 0)-P; u = np.roll(e, 1, 0); return (u[:, 0]*e[:, 1]-u[:, 1]*e[:, 0] > -1e-12).all()
def room_blocks(C):
    if convex(C): return []
    ys = sorted({round(y, 13) for y in C[:, 1]}); lo, hi = C.min(0), C.max(0); o = []
    for p in parts(C):
        p = np.array(p); a, b = p[0, 1], p[2, 1]
        if p[0, 0] > lo[0]+1e-9: o.append([[lo[0]-1, a], [p[0, 0], a], [p[3, 0], b], [lo[0]-1, b]])
        if p[1, 0] < hi[0]-1e-9: o.append([[p[1, 0], a], [hi[0]+1, a], [hi[0]+1, b], [p[2, 0], b]])
    return o
def work(F, sc, nb, h, off=np.array([.37, .21])):
    n = 3*nb; u = np.eye(n); D = {(i, j): (u[i]+u[j] if i != j else u[i]) for i in range(n) for j in range(i, n)}; E, _ = F.near(sc, np.zeros((nb, 3)), off, h, [d.reshape(nb, 3).tolist() for d in D.values()], [None]*len(D), 0., np.zeros((1, 2))); E = dict(zip(D, 2*E)); return np.array([[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(n)] for i in range(n)])
if __name__ == '__main__':
    for z in sys.argv[3:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
    F = near.FORMS['V']()
    for z in sys.argv[2].split(','):
        k, g = z.split(':'); g = float(g)
        t = time.time(); sc, nb = make(k, g); R = work(F, sc, nb, float(sys.argv[1])); w = 100*(np.sort(np.linalg.eigvals(np.linalg.solve(REF[k, g], R)).real)[[0, -1]]-1); print('%-8s %-6g low %7.2f high %7.2f' % (k, g, *w), np.round(100*(np.diag(R)/np.diag(REF[k, g])-1), 2), F.info['unknowns'], F.info['rows'], F.info['points'], 'res %.0e' % F.info['res'], '%.1fs' % (time.time()-t), flush=True)
