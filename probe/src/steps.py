import sys, json, time
from pts import *
out = open(sys.argv[1], 'a')
def cg(K, b, M, tol=1e-8, mx=1500):
    x = 0*b; r = b.copy(); z = M(r); p = z.copy(); g = r@z; b0 = np.sqrt(b@M(b))
    for k in range(mx):
        q = K@p; a = g/(p@q); x += a*p; r -= a*q; z = M(r); gn = r@z
        if np.sqrt(abs(gn)) < tol*b0: return x, k+1
        p = z+gn/g*p; g = gn
    return x, mx
for t in sys.argv[2:]:
    k, m, f = t.split(':'); m = int(m); f = float(f); room = (8.*m, 6.*m); c = (4.2*m, 3.05*m); b = Body(boxshape(1.6, 1.2), Rigid(c, .2), 1e6 if k == 'rigid' else 100., hb=.5*f) if k in ('box', 'rigid') else Body(boxshape(4., .05), Rigid(c, .2), 100., hb=.5*f, p=(4, 3), near=(.15, .05, .0167)) if k == 'sheet' else Body(disc(.8), Rigid(c, 0.), 100., hb=.5*f, fit=False)
    sc = Scene([b], room=room, h=f); L = loads(b, 0, False); x, w, lab = fixedpts(sc, 6); sc.assemble(x, w, lab, L); K = sc.K.tocsr(); N0 = sc.nroom; dg = K.diagonal(); live = dg > 1e-26*dg.max(); live[:N0] &= ~sc.dead; i = np.flatnonzero(live); d = 1/np.sqrt(dg[i]); K = sp.diags(d)@K[i][:, i]@sp.diags(d); K = K.tocsc(); B = d[:, None]*sc.F[i]; n0 = int((i < N0).sum())
    ex = sla.splu(K+1e-13*sp.eye(len(i), format='csc')); z = ex.solve(B)
    for _ in range(6): z += ex.solve(B-K@z)
    # room alone, same splines, no body
    s0 = Scene([], room=room, h=f); g = [gauss(np.unique(q), 4) for q in s0.kr]; X = np.stack(np.meshgrid(g[0][0], g[1][0], indexing='ij'), -1).reshape(-1, 2); s0.assemble(X, np.outer(g[0][1], g[1][1]).ravel(), np.zeros(len(X), int), []); K0 = s0.K.tocsc()[i[:n0]][:, i[:n0]]; D0 = sp.diags(d[:n0]); K0 = (D0@K0@D0).tocsc()
    kb = K[n0:, n0:].tocsc(); fb = sla.splu(kb+1e-13*sp.eye(kb.shape[0], format='csc')); fr = sla.splu(K[:n0, :n0].tocsc()+1e-13*sp.eye(n0, format='csc')); f0 = sla.splu(K0)
    C = abs(K[:n0, n0:]); near = np.flatnonzero(np.asarray(C.sum(1)).ravel() > 0); fn = sla.splu(K[near][:, near].tocsc()+1e-13*sp.eye(len(near), format='csc'))
    both = np.r_[near, np.arange(n0, len(i))]; fj = sla.splu(K[both][:, both].tocsc()+1e-13*sp.eye(len(both), format='csc'))
    def Mb(r): return np.r_[fr.solve(r[:n0]), fb.solve(r[n0:])]
    def Mc(r): return np.r_[f0.solve(r[:n0]), fb.solve(r[n0:])]
    def Md(r): o = Mc(r); o[near] += fn.solve(r[near]); return o
    def Me(r): o = np.zeros_like(r); o[:n0] = f0.solve(r[:n0]); o[both] += fj.solve(r[both]); return o      # room as if empty + one exact block: body and the room splines that meet its coat
    r = dict(task=t, n=len(i), room=n0, near=len(near))
    for nm, M in (('a', lambda r: r), ('b', Mb), ('c', Mc), ('d', Md), ('e', Me)): q = [cg(K, B[:, j], M) for j in range(B.shape[1])]; r[nm] = [v[1] for v in q]; r[nm+'_err'] = float('%.1g' % max(abs((B[:, j]@v[0])/(B[:, j]@z[:, j])-1) for j, v in enumerate(q)))
    print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
