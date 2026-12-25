"""The turned lattice's fluid (one.py's space and rows, unchanged) reduced to a symmetric resistance on the face's node rates, for con.py."""
import numpy as np, scipy.sparse as sp, time
from scipy.sparse.linalg import splu
import one, model as M, cases25 as C
from one import Step, Saddle
KEY = dict(h=1., kap=4., beta=.5, rho=1.6, Kmax=12, qtol=1e-4, ltol=1e-7, ng=6, ox=.37, oy=.21, rot=0., wide=2.2, high=3.2)
def attach(W, o, I):
    q = dict(KEY, **{k: o[k] for k in ('kap', 'rot', 'ox', 'oy')}, mu=o['mu'], s=I['s']); R = o['R']; case = dict(eq='ns', rho=1., box=C.box(-q['wide'] * R, q['wide'] * R, 0., q['high'] * R, left='t', right='t', top='t'), bodies=[C.rigid(C.disc((0., R), R)) if hasattr(C, 'rigid') else dict(kind='rigid', curves=[C.disc((0., R), R)], c=np.array([0., R]))]); sc = M.Scene(case, (q['ox'], q['oy'], q['rot']), dict(M.OPT, h=q['h'])); sc.R = R; f = sc.f; F = W.B[0].F; loop = np.stack([F[:, 0], F[:, 2]], 1).ravel(); nf = len(loop); Q = np.stack([f.v(np.array([1., 0.])), f.v(np.array([0., 1.]))], 1); st = dict(t=None, k=0, tr=None, n=0, sec=0., res=0., asym=0.); W.lat = st
    def fluid(w, xm):
        t0 = time.time(); st['k'] = st['k'] + 1 if st['t'] == w.t else 0; st['t'] = w.t; Y = f.X(xm[loop]); S = Step(sc, Y, q, st['tr'] if st['k'] > 1 else None); st['tr'] = S.tr; Bv = S.face(Y); sd = Saddle(S.All, S.Bl); n = len(sd.d); Rh = -np.r_[sd.d[:, None] * S.Aln[sd.i], Bv[sd.k] / sd.g[:, None]]; Z = np.zeros_like(Rh); E = Rh; lu = splu((sd.M + sd.sh * .1).tocsc())
        for _ in range(4): Z = Z + lu.solve(E); E = Rh - sd.M @ Z
        q_ = float(np.linalg.norm(E) / np.linalg.norm(Rh)); st['res'] = max(st['res'], q_); X = sd.d[:, None] * Z[:n]; P = Z[n:] / sd.g[:, None]; A = S.Ann + S.Aln[sd.i].T @ X + Bv[sd.k].T @ P; st['asym'] = max(st['asym'], float(abs(A - A.T).max() / abs(A).max())); A = .5 * (A + A.T); T = np.kron(Q, np.eye(nf)); A = T.T @ A @ T; dof = np.r_[2 * loop, 2 * loop + 1]; st['n'] += 1; st.setdefault('rs', []).append((round(q_, 16), round(float(np.linalg.eigvalsh(A)[0] / abs(A).max()), 16))); st['sec'] += time.time() - t0; N2_ = 2 * w.N; return sp.csr_matrix((A.ravel(), (np.repeat(dof, len(dof)), np.tile(dof, len(dof)))), (N2_, N2_))
    one.Fac = lambda *a: None          # the symmetric factor is not used: it lost digits here; a factor with row exchanges and refinement instead
    W.fluid = fluid
