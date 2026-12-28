import sys; from scn import *
b = dict(kind='box', a=2.4, b=.02, t=.02, curv=.5, th=.3, gap=1., x=3.1); bs = bodies(b, 100., 1.)
sc = MScene(bs, [[Viscosity(1.)], [Viscosity(100.), Volume(100.)]], room=ROOM); L = [('v', 1, f) for f in bodyloads(bs[0])]; x, w, lab = tri(sc, 1.); sc.assemble(x, w, lab, L)
for r in (1e-9, 1e-11, 1e-13, 1e-15): sc.solve(r); print(r, sc.res, np.diag(sc.P)[[0, 3, 5]], sc.nlive)
t = (lab == 1).nonzero()[0]; print('body points', len(t))
