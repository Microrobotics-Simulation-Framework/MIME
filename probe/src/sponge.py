"""a sponge: water flows through a skeleton that moves and is squeezed. Two motions at one place: v (total flow, keeps volume, runs on into the water) and u (skeleton, lives in the body only).
Truth: triangles with both motions. python sponge.py out name h k K mu ..."""
import sys, json, time
from scn import *
from laws.sieve import Sieve
import scipy.sparse as sp, scipy.sparse.linalg as sla
class Two(tru.Fem):
    """water: visc 1; body: v with visc mf, u with shear ms and volume K, drag k |v - u|^2; force on u. Speeds six points, pressure (of v only) three"""
    def solve(s, mf, ms, K, k, force):
        n = s.nv; G, w, N = s.G, s.w, tru.N_; Lq = tru.L_; ins = (s.tag == 1).astype(float); mu = np.where(s.tag == 1, mf, 1.)
        def visc(c, lam): return [[np.einsum('tq,t,tqa,tqb->tab', w, c, G[..., j], G[..., i], optimize=True)+np.einsum('tq,t,tqa,tqb->tab', w, lam, G[..., i], G[..., j], optimize=True)+(np.einsum('tq,t,tqad,tqbd->tab', w, c, G, G, optimize=True) if i == j else 0) for j in (0, 1)] for i in (0, 1)]
        A, S = visc(mu, 0*mu), visc(ms*ins, K*ins); M = np.einsum('tq,t,qa,qb->tab', w, k*ins, N, N, optimize=True); key = np.unique(np.c_[np.repeat(s.tag, 3), s.T.ravel()], axis=0, return_inverse=True); pd = key[1].reshape(-1, 3); m = len(key[0]); P = lambda a: s.put(a, s.D); B = [s.put(np.einsum('tq,qp,tqa->tpa', w, Lq, G[..., d], optimize=True), pd, s.D, (m, n)) for d in (0, 1)]; Z = None
        Am = sp.bmat([[P(A[0][0]+M), P(A[0][1]), P(-M), Z, -B[0].T], [P(A[1][0]), P(A[1][1]+M), Z, P(-M), -B[1].T], [P(-M), Z, P(S[0][0]+M), P(S[0][1]), Z], [Z, P(-M), P(S[1][0]), P(S[1][1]+M), Z], [-B[0], -B[1], Z, Z, sp.csr_matrix((m, m))]]).tocsr()
        f = force(s.X.reshape(-1, 2), np.repeat(s.tag, 6)).reshape(len(s.T), 6, 2, -1); F = np.zeros((4*n+m, f.shape[3]))
        for d in (0, 1): z = np.zeros((n, f.shape[3])); np.add.at(z, s.D, np.einsum('tq,tqc,qa->tac', w, f[:, :, d], N)); F[(2+d)*n:(3+d)*n] = z
        b = np.unique(s.D[s.tag == 1]); ok = np.zeros(4*n+m, bool); ok[:2*n] = True; ok[s.rim] = ok[s.rim+n] = False; ok[2*n+b] = ok[3*n+b] = True; ok[4*n+1:] = True; fr = np.flatnonzero(ok); U = np.zeros(F.shape); U[fr] = sla.splu(Am[fr][:, fr].tocsc()).solve(F[fr]); s.W = F.T@U; s.U = U; return s
def sponge(name, h, k, K, mu, mf=1.):
    b = bodies(name, 1., h); sc = MScene(b, [[Viscosity(1.)], [Viscosity(mf), Viscosity(mu, field='u'), Volume(K*mu, 'u'), Sieve(k, 'v', 'u')]], (('v', 'flow'), ('u', 'inner', 1)), room=ROOM, h=h); L = [('u', 1, f) for f in bodyloads(b[0])]; x, w, lab = tri(sc, h); sc.assemble(x, w, lab, L).solve(); force = lambda X, t: np.stack([f(X)*(t == 1)[:, None] for _, _, f in L], 2)
    T = refs(sc, lambda room, P, z: Two(room, P, z, gap=gapof(name)).solve(mf, mu, K*mu, k, force), False); e, a, z = pct(sc.P, T[1].W); return dict(scene=name, h=h, k=k, K=K, mu=mu, own=r2(pct(T[0].W, T[1].W)[0]), err=r2(e), mix=r2([a, z]), n=sc.nlive, res=float('%.1g' % sc.res), diag=[float('%.7g' % q) for q in np.diag(sc.P)])
if __name__ == '__main__':
    out = open(sys.argv[1], 'a')
    for t in sys.argv[2:]: a = t.split(':'); q = time.time(); d = sponge(a[0], *[float(z) for z in a[1:]]); d['sec'] = round(time.time()-q); print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()
