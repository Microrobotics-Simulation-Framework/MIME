"""How many functions act at a point, and how many numbers a body owns: counted in the frozen plane code (r7co2's), against my formula; then the same formula in space."""
import numpy as np, look
def count(t):
    sc = look.build(t, 1., {}); W = [b.world() for b in sc.b]; x, w, lab = look.pts(sc, W, 3, 1.); R = sc.rows(x, lab); z = abs(R[0])+abs(R[1])+abs(R[2])+abs(R[4]); n = np.diff(z.tocsr().indptr); d = n[lab == 0]; i = n[lab > 0]
    print(t, 'parts', [len(b.parts) for b in sc.b], 'water: median, 95 %, most', int(np.median(d)), int(np.percentile(d, 95)), d.max(), '| inside', int(np.median(i)), i.max(), '| own numbers: splines', [b.nt for b in sc.b], 'anti-stiffness', [b.nq for b in sc.b])
for t in ('shape:box:100', 'shape:L:100', 'bars:.01', 'mid:1:.01:30', 'bent:1:.5:1e4', 'fork:.1:100'): count(t)
def form(D, parts=1, bodies=1, lengths=2, soft=True, pose=3):
    c, q, m = 4**D, 3**D, (D+1)*(D+2)//2; f = 3 if D == 3 else 1; room = c*(1+D); part = lengths*c; body = (c+q*m+(pose*c if bodies > 1 else 0)) if soft else m; return f*(room+parts*(part+body))
for D in (2, 3): print('formula, dimension', D, dict(one=form(D), four_parts=form(D, 4), two_soft=form(D, 2, 2), two_rigid=form(D, 2, 2, soft=False), one_dense=form(D, lengths=4), two_soft_dense=form(D, 2, 2, 4)))
def own(size, h=.5, loc=1., reach=.5):
    e = lambda g: [max(1, round((a+2*reach)/g)) for a in size]; D = len(size); return 3*int(np.prod([v+3 for v in e(h)])), 3*(D+1)*(D+2)//2*int(np.prod([v+2 for v in e(loc)]))
for s in ((2, 1.6, 1.2), (10, 10, .05)): print('own numbers in space', s, 'splines, anti-stiffness:', own(s))
