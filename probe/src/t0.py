"""checks of the pieces: slopes by differences, maps there and back"""
import numpy as np, cl, mscene as ms
rng = np.random.default_rng(1); X = rng.uniform([1, .6], [5, 3.4], (400, 2)); e = 1e-4
for k in (0., .2, -.2):
    b = dict(ref=[[-.7, -.15], [.7, -.15], [.7, .15], [-.7, .15]], map=dict(k=k, c=[3., 2.], th=.2), mat=ms.mat(10.)); m = cl.Map(b); print(k, 'back/forth', abs(m.forth(np.stack([z[0] for z in m.back(X)], 1))-X).max())
    b['poly'] = m.forth(b['ref']).tolist(); sc = dict(room=[[0, 0], [6, 0], [6, 4], [0, 4]], fluid=ms.mat(rho=100.), bodies=[b], loads=[], drive=[], given=[None], a=24.); F = cl.Form(sc, 1.); Y = X[~cl.inp(X, m)]; Y = Y[cl.dist2(m.ref, *m.back(Y))[0] < 400]; rng2 = rng.standard_normal(F.N)
    f = lambda Z: (lambda r: np.einsum('dnm,nm->dn', r[1], rng2[r[0]]))(F.cols(Z, 0)); c = f(Y); px, mx, py, my = (f(Y+np.array(d)*e) for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
    for i, z in ((1, (px[0]-mx[0])/2/e), (2, (py[0]-my[0])/2/e), (3, (px[1]-mx[1])/2/e), (4, (px[2]-mx[2])/2/e), (5, (py[2]-my[2])/2/e)): print(' slope', i, abs(z-c[i]).max()/abs(c[i]).max(), np.median(abs(z-c[i]))/np.median(abs(c[i])))
