"""tiny.py: how little mass can a combination of functions have, and how much does it change in one step?  python tiny.py TEST cell way"""
import sys, scipy.sparse.linalg as sla
from march2 import *
import scene9
test, cell, dt = sys.argv[1], float(sys.argv[2]), .05; bd, room = form(test, cell); s = scene9.march(test, 'FLAGSHIP')
for t in (.4, .55, .7, .9):
    a, b = [Mats(bd, room, s['pose'](z), nq=6) for z in (t, t+dt)]; ra, rb = reach(a)[0], reach(b)[0]; nb = a.nb; F = ~a.fixed & a.on & b.on; k = np.minimum(ra, rb) > .5*room.H; k[:nb+3] = 1; F &= k; out = []
    for m, G in ((a, F), (a, a.free)):
        M = m.M[G][:, G]; d = sp.diags(1/np.sqrt(M.diagonal())); M = (d@M@d).tocsc(); lu = sla.splu(M); out.append(sla.eigsh(M, k=1, sigma=0, OPinv=sla.LinearOperator(M.shape, lu.solve), return_eigenvectors=False)[0])
    A, B = a.M[F][:, F].tocsc(), b.M[F][:, F].tocsc(); d = sp.diags(1/np.sqrt(A.diagonal())); A, B = (d@A@d).tocsc(), (d@B@d).tocsc(); up = sla.eigsh(B, k=1, M=A, Minv=sla.LinearOperator(A.shape, sla.splu(A).solve), which='LM', return_eigenvectors=False, tol=1e-4)[0]; dn = sla.eigsh(A, k=1, M=B, Minv=sla.LinearOperator(A.shape, sla.splu(B).solve), which='LM', return_eigenvectors=False, tol=1e-4)[0]
    print(test, cell, 't', t, 'smallest scaled mass: carrying %.1e, all functions %.1e; over one step the mass of a combination grows up to x %.3g, falls up to / %.3g' % (*out, up, dn), flush=True)
