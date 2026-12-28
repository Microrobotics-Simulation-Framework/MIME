"""Small 3-D check, own code: one box or sheet in its own edge-spline grid, tilted or bent, so no product sums over room and body together. A = (1-c) room + c own; own part pushed as a flow (det, J), room part read in the room.
python box3t.py OUT name a,b,c x,y,z axis,angle bend mu ar hb ng cs tip"""
import sys, json, time, resource, numpy as np, scipy.linalg as la
from core import spl, knots
def gauss(e, n): x, w = np.polynomial.legendre.leggauss(n); d = np.diff(e)[:, None]; return (np.asarray(e)[:-1, None]+d*(x+1)/2), d*w/2
def rot(ax, t): a = np.array(ax, float); a /= np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]])
def tj(F, tensor):                                 # 10 jets of a product of three one-dim families; F[d] = (3, q, m)
    o = []
    for i, j, k in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
        o.append(np.einsum('ai,bj,ck->abcijk', F[0][i], F[1][j], F[2][k]).reshape(tensor[0], -1) if tensor else (F[0][i][:, :, None, None]*F[1][j][:, None, :, None]*F[2][k][:, None, None, :]).reshape(len(F[0][0]), -1))
    return np.stack(o)
def mul(c, a):
    c = c[:, :, None]; o = np.empty_like(a); o[0] = c[0]*a[0]; o[1:4] = c[1:4]*a[0]+c[0]*a[1:4]
    for i in range(3):
        for j in range(i, 3): n = HI[i, j]; o[n] = c[n]*a[0]+c[1+i]*a[1+j]+c[1+j]*a[1+i]+c[0]*a[n]
    return o
def curl(a, k):                                    # u (3, q, m) and du_i/dx_j (3, 3, q, m) of curl(a e_k)
    i, j = (k+1) % 3, (k+2) % 3; u = np.zeros((3,)+a.shape[1:]); g = np.zeros((3, 3)+a.shape[1:]); u[i] = a[1+j]; u[j] = -a[1+i]
    for l in range(3): g[i, l] = a[HI[j, l]]; g[j, l] = -a[HI[i, l]]
    return u, g
class Map:                                         # x = R b(X) + C; b bends the X-Z plane with curvature k
    def __init__(s, C, R, k): s.C, s.R, s.k = np.array(C, float), R, k
    def fwd(s, X):                                 # x, J (n,3,3), M (n,3,3,3)
        n = len(X); J = np.broadcast_to(np.eye(3), (n, 3, 3)).copy(); M = np.zeros((n, 3, 3, 3)); P = X.copy(); k = s.k
        if k: r = 1/k-X[:, 2]; C, S = np.cos(k*X[:, 0]), np.sin(k*X[:, 0]); P[:, 0] = r*S; P[:, 2] = 1/k-r*C; J[:, 0, 0] = r*k*C; J[:, 0, 2] = -S; J[:, 2, 0] = r*k*S; J[:, 2, 2] = C; M[:, 0, 0, 0] = -r*k*k*S; M[:, 0, 0, 2] = M[:, 0, 2, 0] = -k*C; M[:, 2, 0, 0] = r*k*k*C; M[:, 2, 0, 2] = M[:, 2, 2, 0] = -k*S
        return P@s.R.T+s.C, s.R@J, np.einsum('ab,nbcd->nacd', s.R, M)
    def inv(s, x):
        X = (x-s.C)@s.R
        if s.k: k = s.k; b = 1/k-X[:, 2]; r = np.hypot(X[:, 0], b); X = np.stack([np.arctan2(X[:, 0], b)/k, X[:, 1], 1/k-r], 1)
        return X
def herm(e): i = (e <= 1) & (e >= 0); return np.stack([np.where(e < 0, 1., np.where(i, (1-e)**2*(1+2*e), 0)), np.where(i, -6*e*(1-e), 0), np.where(i, -6+12*e, 0)])
def smooth(t): s = np.clip(t, 0, 1); return s**3*(10-15*s+6*s*s)
def main():
    t0 = time.time(); out, name = sys.argv[1:3]; S = np.array(eval(sys.argv[3]), float); ax = eval(sys.argv[5]); mp = Map(eval(sys.argv[4]), rot(ax[:3], ax[3]), float(sys.argv[6])); mu, ar, hb, ng = float(sys.argv[7]), float(sys.argv[8]), float(sys.argv[9]), int(sys.argv[10]); cs, tip = eval(sys.argv[11]), eval(sys.argv[12]); wo = 1.35; room = (8., 6., 6.)
    kn, el = [], []
    for d in range(3):
        a = S[d]; m = max(1, round(a/hb)); b = np.linspace(-a/2, a/2, m+1); tp = [t for t in tip if t < a/m*.9]; b = np.unique(np.round(np.r_[b, [-a/2+t for t in tp], [a/2-t for t in tp]], 12)); e = np.r_[-a/2-np.array(cs[::-1]), b, a/2+np.array(cs)]; kn.append(knots(e, 3, (-a/2, a/2))); ex = np.r_[-a/2-wo, e, a/2+wo]; x, w = gauss(ex, ng); L = []
        for i in range(len(x)):
            r = np.abs(x[i])-a/2; h = herm(r); h[1] *= np.sign(x[i]); q = dict(x=x[i], w=w[i], c=h, om=1-smooth((r-1)/(wo-1)), inn=bool(abs(x[i][0]) < a/2), own=None)
            if 0 < i < len(x)-1: j, B = spl(kn[d], 3, x[i]); j2, D = spl(kn[d][1:-1], 2, x[i]); q['own'] = ((j[0], B), (j2[0], D))
            L.append(q)
        el.append(L)
    kr = [np.r_[[0.]*4, np.arange(1., L), [L]*4] for L in room]; nB = [len(k)-4 for k in kn]; rB = [len(k)-4 for k in kr]; sh = [[nB[d]-(d == k) for d in range(3)] for k in range(3)]; rs = [[rB[d]-(d == k) for d in range(3)] for k in range(3)]; o = np.cumsum([0]+[int(np.prod(q)) for q in sh+rs]); N = int(o[-1]); K = np.zeros((N, N), order='F'); F = np.zeros((N, 8)); st = dict(npt=0, nf=0, jets=0., blas=0., put=0., V=0.)
    dead = np.ones(N, bool); dead[:o[3]] = False
    for k in range(3): I = np.stack(np.meshgrid(*[np.arange(n) for n in rs[k]], indexing='ij'), -1).reshape(-1, 3); ok = np.ones(len(I), bool); [ok.__iand__((I[:, d] >= 2-(d == k)) & (I[:, d] < rs[k][d]-2+(d == k))) for d in range(3)]; dead[o[3+k]:o[4+k]] = ~ok
    def roompart(x, r):                            # (1-c) x room splines at any points: flow, slopes, columns
        P = [(spl(kr[d], 3, x[:, d]), spl(kr[d][1:-1], 2, x[:, d])) for d in range(3)]; U, G, I = [], [], []
        for k in range(3):
            f = [P[d][1 if d == k else 0] for d in range(3)]; j = [f[d][0][:, None]+np.arange(f[d][1].shape[2]) for d in range(3)]; a = tj([q[1] for q in f], None); a = a if r is None else mul(r, a); J = ((j[0][:, :, None, None]*rs[k][1]+j[1][:, None, :, None])*rs[k][2]+j[2][:, None, None, :]).reshape(len(x), -1); c, z = np.unique(J, return_inverse=True); z = z.reshape(J.shape)
            if (J == J[0]).all(): b = a; c = J[0]
            else: b = np.zeros((10, len(x), len(c))); b[:, np.arange(len(x))[:, None], z] = a
            u, g = curl(b, k); U.append(u); G.append(g); I.append(c+o[3+k])
        return np.concatenate(U, 2), np.concatenate(G, 3), np.concatenate(I)
    def put(U, G, I, w, m, inn, X=None, x=None):
        t = time.time(); W = np.sqrt(w*m)[:, None]; s2 = 2**.5; B = np.concatenate([s2*W*G[0, 0], s2*W*G[1, 1], s2*W*G[2, 2], W*(G[0, 1]+G[1, 0]), W*(G[0, 2]+G[2, 0]), W*(G[1, 2]+G[2, 1])]+([np.sqrt(w*ar)[:, None]*U[i] for i in range(3)] if ar else [])); Ke = B.T@B; st['blas'] += time.time()-t; t = time.time(); K[np.ix_(I, I)] += Ke; st['put'] += time.time()-t; st['npt'] += len(w); st['nf'] += len(w)*len(I); st['V'] += w.sum()
        if inn: v = 1/S.prod(); z = 0*w; a, b, h = (x-mp.C).T; f = np.stack([np.stack([z+1, z, z]), np.stack([z, z+1, z]), np.stack([z, z, z+1]), np.stack([z, -h, b]), np.stack([h, z, -a]), np.stack([-b, a, z]), np.stack([a, z, -h]), np.stack([z, z, 6*(X[:, 0]/S[0])**2-.5])])*v; F[I] += np.einsum('ndq,dqi,q->in', f, U, w)
    t1 = time.time()
    for ex in el[0]:
        for ey in el[1]:
            for ez in el[2]:
                E = (ex, ey, ez); t = time.time(); w = np.einsum('a,b,c->abc', *[e['w']*e['om'] for e in E]).ravel()
                if w.max() < 1e-15: continue
                X = np.stack(np.meshgrid(*[e['x'] for e in E], indexing='ij'), -1).reshape(-1, 3); x, J, M = mp.fwd(X)
                det = np.linalg.det(J); w = w*det; Ji = np.linalg.inv(J); c = tj([e['c'][:, :, None] for e in E], (len(X),))[:, :, 0]; inn = all(e['inn'] for e in E); U, G, I = [], [], []
                if all(e['own'] for e in E):
                    for k in range(3): f = [E[d]['own'][1 if d == k else 0] for d in range(3)]; a = mul(c, tj([q[1] for q in f], (len(X),))); u, g = curl(a, k); U.append(u); G.append(g); I.append(o[k]+np.ravel_multi_index(np.meshgrid(*[q[0]+np.arange(q[1].shape[2]) for q in f], indexing='ij'), sh[k]).ravel())
                    u, g = np.concatenate(U, 2), np.concatenate(G, 3); Jd = J/det[:, None, None]; dl = np.einsum('nab,nbac->nc', Ji, M); dJ = (M-J[:, :, :, None]*dl[:, None, None])/det[:, None, None, None]  # d(J/det)_ab / dX_c
                    T = np.einsum('nab,bcnm->acnm', Jd, g, optimize=True)
                    if mp.k: T = T+np.einsum('nabc,bnm->acnm', dJ, u, optimize=True)
                    U, G, I = [np.einsum('nab,bnm->anm', Jd, u, optimize=True)], [np.einsum('acnm,ncd->adnm', T, Ji, optimize=True)], [np.concatenate(I)]
                if not inn:                        # 1 - c in room coordinates
                    r = -c; r[0] += 1; gX = r[1:4].T; H = np.empty((len(X), 3, 3))
                    for i in range(3):
                        for j in range(3): H[:, i, j] = r[HI[i, j]]
                    gx = np.einsum('na,nai->ni', gX, Ji); H = np.einsum('nab,nai,nbj->nij', H-np.einsum('nc,ncab->nab', gx, M), Ji, Ji); r = np.stack([r[0], *gx.T, H[:, 0, 0], H[:, 1, 1], H[:, 2, 2], H[:, 0, 1], H[:, 0, 2], H[:, 1, 2]]); q = roompart(x, r); U.append(q[0]); G.append(q[1]); I.append(q[2])
                U, G, I = np.concatenate(U, 2), np.concatenate(G, 3), np.concatenate(I); st['jets'] += time.time()-t; put(U, G, I, w, mu if inn else 1., inn, X, x)
    tc = time.time()-t1; pc, ff = st['npt'], st['nf']/st['npt']; nr = 8 if mp.k or abs(ax[3]) > 1e-12 else 6
    for i in range(8):
        for j in range(6):
            for k in range(6):
                q = [gauss([a, a+1], nr) for a in (i, j, k)]; x = np.stack(np.meshgrid(*[v[0][0] for v in q], indexing='ij'), -1).reshape(-1, 3); w = np.einsum('a,b,c->abc', *[v[1][0] for v in q]).ravel(); X = mp.inv(x); w = w*(1-np.prod(1-smooth((np.abs(X)-S/2-1)/(wo-1)), axis=1))
                if w.max() < 1e-15: continue
                m = w > 1e-15; q = roompart(x[m], None); put(*q, w[m], 1., False)
    tb = time.time()-t1; dg = np.diag(K).copy(); live = np.flatnonzero((dg > 0) & ~dead); K = K[np.ix_(live, live)]; F = F[live]; d = 1/np.sqrt(dg[live]); K *= d[:, None]; K *= d[None]; i = np.arange(len(live)); K[i, i] += 1e-11; b = d[:, None]*F; t = time.time(); L = la.cho_factor(K, lower=True, check_finite=False); K[i, i] -= 1e-11; z = la.cho_solve(L, b)
    for _ in range(8): z += la.cho_solve(L, b-K@z)
    P = b.T@z; R = np.linalg.inv(P[:6, :6]); row = dict(name=name, size=S.tolist(), ax=ax, bend=mp.k, mu=mu, ar=ar, hb=hb, ng=ng, cs=cs, tip=tip, N=len(live), points=pc, room_points=st['npt']-pc, functions=round(ff), build_coat=round(tc, 1), jets=round(st['jets'], 1), blas=round(st['blas'], 1), put=round(st['put'], 1), build=round(tb, 1), solve=round(time.time()-t, 1), res=float('%.1g' % (abs(b-K@z).max()/abs(b).max())), volume=st['V'], P=[float('%.6g' % v) for v in np.diag(P)], R=[float('%.6g' % v) for v in np.diag(R)], R02=float('%.6g' % R[0, 2]), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2), total=round(time.time()-t0, 1)); print(json.dumps(row)); open(out, 'a').write(json.dumps(row)+'\n')
if __name__ == '__main__': main()
