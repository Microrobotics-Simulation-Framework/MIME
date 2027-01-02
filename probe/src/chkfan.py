"""chk.py: P's slopes by differences; the strain and (c . grad) u that fill gives against differences of its own u; the table's flow nought on the skin"""
import numpy as np, c3d
from c3d import *
rng = np.random.default_rng(0); hf = np.ones(3); h = 1e-5; bad = 0; top = 0
for _ in range(300):
    x = rng.uniform(-1.5, 1.5, 3)
    if (abs(x) < 1).all(): x[rng.integers(3)] = 1.2
    if (abs(abs(x)-1) < 1e-3).any(): continue
    g, H = np.zeros(3), np.zeros((3, 3)); top = max(top, c3d.pfac(x, hf, .25, 1., g, H)); gg = np.zeros(3); HH = np.zeros((3, 3)); a, b = np.zeros(3), np.zeros(3); W = np.zeros((3, 3))
    for k in range(3): e = np.zeros(3); e[k] = h; gg[k] = (c3d.pfac(x+e, hf, .25, 1., a, W)-c3d.pfac(x-e, hf, .25, 1., b, W))/2/h; HH[k] = (a-b)/2/h
    bad = max(bad, abs(g-gg).max()/(1+abs(g).max()), abs(H-HH).max()/(1+abs(H).max()))
print('P slopes', bad, 'largest P', top)
INN = lambda X, x: (np.linalg.solve(np.vstack([X.T, np.ones(4)]), np.r_[x, 1]) > -1e-9).all()
for P in (0, 1):
    s = setup(dict(lat=[.3], dep=[.05, .2, .5], n=4, nd=3, hr=.5, c=.5, mir=[0, 1], ax=0, cen=[0, 0, 1.3], rho=1., dt=1., eps=1e-9, thin=[0, .04, .15], P=0, fan=2*P)); print('fan', 2*P, 'body', s.nbody, 'all', s.N)
    cen = np.array([0., 0, 1.3]); w1 = w2 = w3 = 0; n = 0; kn = s.kn; place = lambda x: [np.searchsorted(kn[d], x[d])-1 for d in range(3)]
    def go(X, t, u_, am):
        k = place(X[0]); x0 = np.array([kn[d][k[d]] for d in range(3)]); ce = np.array([kn[d][k[d]+1]-kn[d][k[d]] for d in range(3)]); m = len(X); B = [np.zeros((m, z, 310)) for z in (3, 5, 3)]
        c3d.fill(X, np.ones(m), t, np.full(m, u_), s.w.M[t], s.w.Ai[t], s.S[0].C[k[0]], s.S[1].C[k[1]], s.S[2].C[k[2]], x0, ce, cen, np.eye(3), False, s.half, s.c, np.zeros(3), np.zeros(3), am, np.array([True]*3), False, *B, s.PL, s.edge); return [b@am for b in B]
    for t in rng.integers(0, len(s.T), 80):
        u_ = int(rng.integers(12)); xl = rng.dirichlet(np.ones(4)*3)@s.w.X[t][list(SUB[u_])]; x = xl+cen
        if x[1] < 1e-3 or (abs(abs(xl)-1) < 1e-3).any() or x[2] < 1e-3: continue
        h = 1e-6; U, S_, A_ = go(np.array([x]+[x+h*z*I3[d] for d in range(3) for z in (1, -1)]), t, u_, rng.normal(size=310)); n += 1
        G = np.stack([(U[1+2*d]-U[2+2*d])/2/h for d in range(3)], 1); S = np.array([G[0, 0]-G[1, 1], np.sqrt(2)*(G[0, 0]+G[1, 1]-2*G[2, 2])/np.sqrt(6), G[0, 1]+G[1, 0], G[0, 2]+G[2, 0], G[1, 2]+G[2, 1]]); w1 = max(w1, abs(S-S_[0]).max()/abs(G).max()); w2 = max(w2, abs(G@U[0]-A_[0]).max()/abs(G@U[0]).max()); w3 = max(w3, abs(np.trace(G))/abs(G).max())
    print('places', n, 'strain', w1, 'carry', w2, 'divergence', w3)
    am = np.zeros(310); am[:84] = rng.normal(size=84); q = [0, 0]; n = 0
    for t in range(len(s.T)):                                  # on the faces and just off them
        v = [a for a in range(4) if (abs(s.P[s.T[t, a]]) < 1+1e-9).all()]
        if len(v) < 3: continue
        f = s.P[s.T[t, v]]; xl = f.mean(0); o = np.array([xl[d]/abs(xl[d]) if (abs(f[:, d]-f[0, d]) < 1e-9).all() and abs(abs(xl[d])-1) < 1e-9 else 0. for d in range(3)]); u_ = [i for i in range(12) if INN(s.w.X[t][list(SUB[i])], xl)]; a = am.copy(); a[:84][np.tile(s.skin[s.w.dof[t]], 3)] = 0; n += 1
        for i, z in enumerate((1e-9, 1e-3)): q[i] = max(q[i], abs(go((xl+cen+z*o)[None], t, u_[0], a)[0]).max())
    print('faces', n, 'table flow 1e-9 and 1e-3 off the skin', q)
    # the whole flow (coat and room amounts) across random places of the coat's outside and of cell faces: size of jump over a step of 1e-9
    am = rng.normal(size=310); J = 0; n = 0
    for t in range(0, len(s.T), 3):                            # the coat's amounts on its own outside must leave no flow
        v = [a for a in range(4) if (abs(abs(s.P[s.T[t, a]]).max()-1.5) < 1e-9)]
        if len(v) < 3: continue
        xl = s.P[s.T[t, v]].mean(0)*(1-1e-10); u_ = [i for i in range(12) if INN(s.w.X[t][list(SUB[i])], xl)]; a0 = np.zeros(310); a0[:112] = am[:112]
        if u_: J = max(J, abs(go((xl+cen)[None], t, u_[0], a0)[0]).max()); n += 1
    print('outside faces', n, 'flow of the coat there', J)
