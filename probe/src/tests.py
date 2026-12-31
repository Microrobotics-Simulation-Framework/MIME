"""tests.py: the first week's numbers. python tests.py NAME ... Every test has a planted fault."""
import sys, numpy as np, scipy.sparse as sp, form as fo, grid as gr, step as st, kern as kn
def resist(F, q, dt=None, want=None, theta=None, degree=None):
    """the pushes needed for unit speeds: (3 bodies x 3 bodies); at rest, or one step from rest"""
    c = F.place(q); pc = F.pieces(c, theta, degree); M, K, _ = F.sums(c, pc, 3 if dt else 2); Mw, Kw = F.weakm(c); A = K+F.eps*Kw
    if dt: A = A+(M+F.eps*Mw)/dt
    m = len(F.told); x, r = st.told_solve(A.tocsr(), np.zeros((F.n, m)), F.told, np.eye(m), True); return r, pc, A, x
def week1(second=2):
    """a disc over the floor at rest: against the exact values. Planted: eps wrong by a sign must stop"""
    ex = {.1: (467.04, 35.510, 20.005), .01: (13469, 95.69, 58.02), .001: (421933, 287.7, 180.7)}
    for lev in (1., .5):
        F = fo.Form((8, 6), [dict(R=.8)], 1., level=lev, sn=.05, L=.5, B=.3, second=second)
        for g, e in ex.items(): r, pc, *_ = resist(F, [4.03, .8+.8*g, .3]); print('cell %.3f gap %.3f R: towards, along, turning off by %% ' % (F.H, g), np.round([100*(r[i, i]/v-1) for i, v in zip((1, 0, 2), e)], 3), 'pieces', len(pc[3]), 'area %.1e' % (pc[1].sum()-F.area+sum(F.solid)), flush=True)
def turned():
    """mid-room: the polygon turned by parts of a side; cells"""
    for lev in (1., .5):
        F = fo.Form((8, 6), [dict(R=.8)], 1., level=lev); a = 2*np.pi/F.N['n']*lev; R = [np.diag(resist(F, [4.15, 3.05, z*a])[0]) for z in (0, .13, .37, .5, .77)]; print('cell', F.H, 'drag', R[0], 'moved by turning %', 100*np.ptp(R, 0)/R[0], flush=True)
def epsilon():
    """R13 on, ten times, off, negative (planted)"""
    for e in (2.5e-6, 1e-5, 1e-4, 0., -1e-5):
        for b, q in (([dict(R=.8)], [4.15, 3.05, 0]), ([dict(box=[2., 1.6])], [4.15, 3.05, .2]), ([dict(R=.8), dict(R=.8)], [3.2, 3, 0, 4.808, 3, 0])):
            F = fo.Form((8, 6), b, 1., eps=e)
            try: r, _, A, _ = resist(F, q); d = 1/np.sqrt(A.diagonal()); fr = np.setdiff1d(np.arange(F.n), F.told); B = (sp.diags(d)@A@sp.diags(d)).tocsr()[fr][:, fr]; f = st.factor(B, True); print(e, len(b), np.diag(r)[:3], 'condition %.1e' % cond(B, f), flush=True)
            except st.Stop as x: print(e, 'STOP', x, flush=True)
def cond(B, f):
    v = np.random.default_rng(0).normal(size=B.shape[0]); w = v.copy()
    for _ in range(60): v = B@v; a = np.linalg.norm(v); v /= a; w = np.ravel(f(w)); b = np.linalg.norm(w); w /= b
    return a*b
def degree():
    """the sums: degree 10 against 14 and theta 1 against 1/2; planted: theta 4"""
    for b, q in (([dict(R=.8)], [4.03, .8008, 0]), ([dict(box=[2., 1.6])], [4.15, 1.2, .2]), ([dict(R=.8), dict(box=[2., 1.6])], [3.63, 3.078, 0, 3.03, 1.47, 0])):
        F = fo.Form((8, 6), b, 100.); r0 = resist(F, q)[0]; e = [abs(resist(F, q, theta=t, degree=g)[0]-r0).max()/abs(r0).max() for t, g in ((1., 14), (.5, 10), (.5, 14), (4., 10))]; print('off by, (1,14) (.5,10) (.5,14) planted (4,10):', e, flush=True)
def slide():
    """a disc slid past a held box's corner at rest, 81 places .001 apart: off one smooth curve. Planted: 1e-4 on one place"""
    F = fo.Form((8, 6), [dict(R=.8), dict(box=[2., 1.6])], 1.); x = np.arange(81)*1e-3; R = np.array([resist(F, [3.99+z, 3.078, 0, 3.03, 1.47, 0])[0][:, 0] for z in x]); t = (x-.04)/.04
    def off(R): return [float(np.abs(y-np.polynomial.chebyshev.chebval(t, np.polynomial.chebyshev.chebfit(t, y, 11))).max()/abs(R).max()) for y in R.T]
    R2 = R.copy(); R2[40] *= 1+1e-4; print('off the curve', np.max(off(R)), 'planted', np.max(off(R2)), 'by row', off(R), flush=True)
def room():
    """the room alone under a load: the energy rises with finer cells, never above the finer one's. Planted: sums of low degree"""
    f = lambda X: np.sin(2.1*X[:, 0]+.3)*np.cos(1.7*X[:, 1])*50; o = []
    for lev in (2., 1., .5, .25):
        F = fo.Form((8, 6), [], 1., level=lev, eps=0.); c = F.place(np.zeros((0, 3))); pc = F.pieces(c); K = F.sums(c, pc, 2)[1]; G = F.G[0]; T, _ = fo.RULE[14]; V = c['V']; X = V[:, 0][:, None]+T[None, :, :1]*(V[:, 1]-V[:, 0])[:, None]+T[None, :, 1:2]*(V[:, 2]-V[:, 0])[:, None]; A = abs(np.cross(np.c_[V[:, 1]-V[:, 0], np.zeros(len(V))], np.c_[V[:, 2]-V[:, 0], np.zeros(len(V))])[:, 2])/2
        l = np.stack([1-T[:, 0]-T[:, 1], T[:, 0], T[:, 1]], 1); B = kn.MULT*np.prod(l[:, None]**gr.POW, 2); q = np.einsum('t,q,tq,qr,tri->ti', A, T[:, 2], f(X.reshape(-1, 2)).reshape(X.shape[:2]), B, F.C, optimize=True); b = np.zeros(F.n+1); np.add.at(b, np.where(F.Col >= 0, F.Col, F.n), q); b = b[:-1]; y = np.ravel(st.factor(K, True)(b)); o.append(b@y/2)
    print('energy at cells .5 .25 .125 .0625:', o, 'rises:', np.diff(o), flush=True)
if __name__ == '__main__': [globals()[n]() for n in sys.argv[1:]]
