"""third opinion: the plain triangles of core.FEM on my mesh.  third.py q scene..."""
from att import *
from core import FEM
for t in sys.argv[2:]:
    q = float(sys.argv[1]); o = {}; r = build(t, o); L = lds(r); r.sc.gd = 100.; M = msh(r, t, o, q, 3); f = FEM(r.sc, M, L); P = r.T.T@f.P@r.T; R = truth(r, t, o, L, 2., 3); print(t, len(M[1]), dict(zip(r.names, dp(P, R.P).round(2))), 'mix', mixt(P, R.P, r.ns), 'areas', [round(float(_), 5) for _ in [(mine._ar(M[0][M[1][M[2] == i]])).sum()/2 for i in range(len(r.b)+1)]], flush=True)
