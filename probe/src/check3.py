"""checks of the parts, small: slopes of the distance, exact values, volumes"""
import sys, numpy as np; sys.path.insert(0, 'r8tst'); from scene3 import Scene3; import form3 as f3, glob
def fd(d, x, e=1e-4):
    J = d(x); w = 0
    for a in range(3): h = np.zeros(3); h[a] = e; p, m = d(x+h), d(x-h); w = max(w, np.abs((p[0]-m[0])/2/e-J[1+a]).max(), max(np.abs((p[1+i]-m[1+i])/2/e-J[4+k]).max() if j == a else 0 for k, (i, j) in enumerate(f3.II)))
    return w
r = np.random.default_rng(1)
for n in sys.argv[1:] or ['box3', 'tilt3', 'ball3', 'sheet-100-0.1-3.0-None-0']:
    S = Scene3('r8tst/scenes3/%s.json' % n); F = f3.Form(S, 1.); b = F.b[0]; x = r.uniform([1.5, 1, 1], [6.5, 5, 5], (300, 3)); x = x[S.where(x) == -1]; x = x[b.dist(x) > .05]; print(n, 'slopes off by', fd(b.d, x), 'functions', F.nr, [q.np*q.nf for q in F.b], 'x3')
    q = np.array([[.1, .2, b.half[2]+t] for t in (.3, .1, .03, .01, .001, 1e-4)]); y = b.fwd(q); print('   d/true over a face', b.d(y)[0]/(np.array([.3, .1, .03, .01, .001, 1e-4]) if b.shape != 'ball' else b.dist(y)))
    if b.shape != 'ball':           # against plain sums over a fine mesh
        z = np.array([b.half+[.3, .2, .1], [b.half[0]+.1, 0, 0], [b.half[0]+.3, .1, b.half[2]+.001]]); g = lambda m: (np.arange(m)+.5)/m*2-1; tot = 0
        for a in range(3):
            j, k = [v for v in range(3) if v != a]; m = 600; U, V = np.meshgrid(g(m)*b.half[j], g(m)*b.half[k])
            for sg in (-1, 1): p = np.zeros((m*m, 3)); p[:, a] = sg*b.half[a]; p[:, j] = U.ravel(); p[:, k] = V.ravel(); P = b.fwd(p); tot = tot+np.array([(np.linalg.norm(P-v, axis=1)**-5.).sum() for v in b.fwd(z)])*4*b.half[j]*b.half[k]/m/m
        print('   sum', tot*3/2/np.pi, 'closed', b.S5(b.fwd(z))[0])
    import time; t = time.time(); X, W, L, O, _ = F.points(); print('   points', len(X), 'by owner', {int(o): int((O == o).sum()) for o in np.unique(O)}, 'sec', round(time.time()-t, 1))
    if len(X) < 9e5:
        v = 0; t = time.time(); vol = np.zeros(2)
        for a in range(0, len(X), 40000): y, l, o = X[a:a+40000], L[a:a+40000], O[a:a+40000]; R, FF, Hs = F.factors(y, l); rr = np.clip(1-sum(Hs), 0, None); su = rr+sum(Hs); k = np.where(o == -1, rr/su, np.where(o == 0, Hs[0]/su, 1)); np.add.at(vol, l+1, W[a:a+40000]*k)
        print('   volumes', vol, 'true', np.prod(S.room)-S.bodies[0].vol, S.bodies[0].vol, 'sec', round(time.time()-t, 1))
