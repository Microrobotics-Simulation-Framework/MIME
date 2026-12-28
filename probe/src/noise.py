"""stretch along a face, read closer and closer to it, from both sides (a law on a face needs it)"""
from scn import *
b = bodies('bent', 1., 1.); sc = MScene(b, [[Viscosity(1.)], [Viscosity(1.), Volume(1.)]], room=ROOM, readp=1); L = [('v', 1, f) for f in bodyloads(b[0])]; x, w, lab = tri(sc, 1.); sc.assemble(x, w, lab, L).solve(); a, c = b[0].P, np.roll(b[0].P, -1, 0); t = c-a; t /= np.hypot(*t.T)[:, None]; n = np.c_[t[:, 1], -t[:, 0]]; Z = (a+c)/2; ref = None
for e in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
    D = [np.einsum('na,nabc,nb->nc', t, sc.at(r, Z+s*e*n, 'v')[1], t) for r, s in ((1, -1), (0, 1))]; print(e, 'inside - outside, largest / size of it', float('%.2g' % (abs(D[0]-D[1]).max()/abs(D[0]).max())), 'inside against 1e-3', 0 if ref is None else float('%.2g' % (abs(D[0]-ref).max()/abs(ref).max())), flush=True); ref = D[0] if ref is None else ref
