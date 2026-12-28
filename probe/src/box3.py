"""3-D check of the carried spline grid: one level box (any stiffness) in a closed box room, at rest or one step from still fluid. A = (1-c) room edge splines + c body edge splines, u = curl A.
python box3.py OUT name a,b,c x,y,z mu ar hb ng cs tip"""
import sys, json, time, numpy as np, scipy.linalg as la, resource
from coat import basis, gauss, herm, smooth
def knots(e, dbl, p): k = [e[0]]*(p+1); [k.extend([e[i]]*(p-1 if i in dbl else 1)) for i in range(1, len(e)-1)]; return np.array(k+[e[-1]]*(p+1), float)
def pair(kn, p, x, drop=0):                        # values and two slopes of B (degree p) and its partner D (degree p-1): (3, points, n)
    B = basis(kn, p, x); D = np.zeros((3, len(x), len(kn)-p-2)); q = basis(kn[1:-1], p-1, x); w = p/(kn[p+1:-1]-kn[1:-p-1]); D = q*w[None, None]; return (B[:, :, drop:B.shape[2]-drop], D[:, :, drop-1:D.shape[2]-drop+1]) if drop else (B, D)
H2 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]; HI = {}
for n, (i, j) in enumerate(H2): HI[i, j] = HI[j, i] = 4+n
def jets(F):                                       # F[d] = (3, q, m): tensor jets (10, q^3, m^3)
    o = []; X, Y, Z = F
    for i, j, k in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)): o.append(np.einsum('ai,bj,ck->abcijk', X[i], Y[j], Z[k]).reshape(X.shape[1]*Y.shape[1]*Z.shape[1], -1))
    return np.stack(o)
def mul(c, a):                                     # c (10, q), a (10, q, m)
    c = c[:, :, None]; o = np.empty_like(a); o[0] = c[0]*a[0]
    for d in range(3): o[1+d] = c[1+d]*a[0]+c[0]*a[1+d]
    for n, (i, j) in enumerate(H2): o[4+n] = c[4+n]*a[0]+c[1+i]*a[1+j]+c[1+j]*a[1+i]+c[0]*a[4+n]
    return o
def flow(a, k):                                    # speed (3) and strain rows (6: xx yy zz, 2xy 2xz 2yz) of curl(a e_k)
    i, j = (k+1) % 3, (k+2) % 3; z = np.zeros_like(a[0]); u = [z]*3; u[i] = a[1+j]; u[j] = -a[1+i]; g = [[z]*3 for _ in range(3)]
    for l in range(3): g[i][l] = a[HI[j, l]]; g[j][l] = -a[HI[i, l]]
    return np.stack(u), np.stack([g[0][0], g[1][1], g[2][2], g[0][1]+g[1][0], g[0][2]+g[2][0], g[1][2]+g[2][1]])
def main():
    t0 = time.time(); out, name = sys.argv[1:3]; S = np.array(eval(sys.argv[3]), float); C = np.array(eval(sys.argv[4]), float); mu, ar, hb, ng = float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]); cs = eval(sys.argv[9]); tip = eval(sys.argv[10]); wo = 1.35; room = (8., 6., 6.); p = 3
    A = []                                         # per direction: element list with points, weights, both families
    for d in range(3):
        a = S[d]; m = max(1, round(a/hb)); b = np.linspace(-a/2, a/2, m+1); b = np.unique(np.round(np.r_[b, [-a/2+t for t in tip if t < a/m*.9], [a/2-t for t in tip if t < a/m*.9]], 12)); e = np.r_[-a/2-np.array(cs[::-1]), b, a/2+np.array(cs)]; nc = len(cs); kn = knots(e, [nc, nc+len(b)-1], p); ex = np.r_[-a/2-wo, e, a/2+wo]
        el = []; kr = np.r_[[0.]*4, np.arange(1., room[d]), [room[d]]*4]
        for i in range(len(ex)-1):
            x, w = gauss(ex[i:i+2], ng); inn = 0 < i < len(ex)-2; r = np.abs(x)-a/2; f, f1, f2 = herm(r); s = np.sign(x); c = np.stack([f, f1*s, np.where(r > 0, f2, 0)]); om = 1-smooth((r-1)/(wo-1))[0]; own = pair(kn, p, x) if inn else None; rm = pair(kr, p, x+C[d], 2)
            el.append(dict(x=x, w=w*om, c=c, in_=abs(x[0]) < a/2, own=None if own is None else [(q[:, :, ix], ix) for q in own for ix in [np.flatnonzero(abs(q[0]).max(0)+abs(q[1]).max(0) > 0)]], rm=[(q[:, :, ix], ix) for q in rm for ix in [np.flatnonzero(abs(q[0]).max(0)+abs(q[1]).max(0) > 0)]]))
        rl = []
        for i in range(int(room[d])): x, w = gauss([i, i+1], 6); r = np.abs(x-C[d])-a/2; om = 1-smooth((r-1)/(wo-1))[0]; rm = pair(kr, p, x, 2); rl.append(dict(x=x-C[d], w=w, om=om, rm=[(q[:, :, ix], ix) for q in rm for ix in [np.flatnonzero(abs(q[0]).max(0)+abs(q[1]).max(0) > 0)]]))
        A.append(dict(el=el, rl=rl, nB=len(kn)-p-1, rB=len(kr)-p-1-4))
    nB = [q['nB'] for q in A]; rB = [q['rB'] for q in A]; sh = [[nB[d]-(d == k) for d in range(3)] for k in range(3)]; rs = [[rB[d]+(d == k) for d in range(3)] for k in range(3)]; o = np.cumsum([0]+[int(np.prod(q)) for q in sh]+[int(np.prod(q)) for q in rs]); N = int(o[-1]); K = np.zeros((N, N), order='F'); F = np.zeros((N, 8)); npt = 0; nf = 0; ops = 0.; V = 0.
    def add(E, coat):
        nonlocal npt, nf, ops, V
        q = [e['w'] for e in E]; w = np.einsum('a,b,c->abc', *q).ravel()
        if not coat: w = w*(1-np.einsum('a,b,c->abc', *[e['om'] for e in E]).ravel())
        if w.max() <= 1e-15: return
        inn = coat and all(e['in_'] for e in E); has = coat and all(e['own'] is not None for e in E); U, G, I = [], [], []; cj = jets([e['c'][:, :, None] for e in E])[:, :, 0] if coat else None
        if has:
            for k in range(3): f = [E[d]['own'][1 if d == k else 0] for d in range(3)]; a = mul(cj, jets([z[0] for z in f])); u, g = flow(a, k); U.append(u); G.append(g); I.append(o[k]+np.ravel_multi_index(np.meshgrid(*[z[1] for z in f], indexing='ij'), sh[k]).ravel())
        if not inn:
            r = None
            if coat: r = -cj; r[0] += 1
            for k in range(3): f = [E[d]['rm'][1 if d == k else 0] for d in range(3)]; a = jets([z[0] for z in f]); a = mul(r, a) if coat else a; u, g = flow(a, k); U.append(u); G.append(g); I.append(o[3+k]+np.ravel_multi_index(np.meshgrid(*[z[1] for z in f], indexing='ij'), rs[k]).ravel())
        U = np.concatenate(U, 2); G = np.concatenate(G, 2); I = np.concatenate(I); m = mu if inn else 1.; W = np.sqrt(w*m)[None, :, None]*np.sqrt(np.array([2, 2, 2, 1, 1, 1.]))[:, None, None]; B = (G*W).reshape(-1, len(I)); Ke = B.T@B; ops += 1.*B.shape[0]*len(I)**2; V += w.sum()
        if ar: M = (U*np.sqrt(w*ar)[None, :, None]).reshape(-1, len(I)); Ke += M.T@M
        K[np.ix_(I, I)] += Ke; npt += len(w); nf += len(w)*len(I)
        if inn:
            X = np.stack(np.meshgrid(*[e['x'] for e in E], indexing='ij'), -1).reshape(-1, 3); v = 1/S.prod(); z = 0*X[:, 0]; x, y, h = X.T; f = np.stack([np.stack([z+1, z, z]), np.stack([z, z+1, z]), np.stack([z, z, z+1]), np.stack([z, -h, y]), np.stack([h, z, -x]), np.stack([-y, x, z]), np.stack([x, z, -h]), np.stack([z, z, 6*(x/S[0])**2-.5])])*v; F[I] += np.einsum('ndq,dqi,q->in', f, U, w)
    t = time.time()
    for ex in A[0]['el']:
        for ey in A[1]['el']:
            for ez in A[2]['el']: add((ex, ey, ez), True)
    tc = time.time()-t; pc, ff = npt, nf/npt
    for ex in A[0]['rl']:
        for ey in A[1]['rl']:
            for ez in A[2]['rl']: add((ex, ey, ez), False)
    tb = time.time()-t; d = K.diagonal().copy(); d[d <= 0] = 1; d = 1/np.sqrt(d); K *= d[:, None]; K *= d[None]; K[np.diag_indices(N)] += 1e-11; b = d[:, None]*F; t = time.time(); L = la.cho_factor(K, lower=True, overwrite_a=False, check_finite=False); K[np.diag_indices(N)] -= 1e-11; z = la.cho_solve(L, b)
    for _ in range(8): z += la.cho_solve(L, b-K@z)
    res = float(abs(b-K@z).max()/abs(b).max()); P = b.T@z; R = np.linalg.inv(P[:6, :6]); row = dict(name=name, size=S.tolist(), mu=mu, ar=ar, hb=hb, ng=ng, cs=cs, tip=tip, N=N, room=int(o[6]-o[3]), points=pc, room_points=npt-pc, functions=round(ff), build_coat=round(tc, 1), build=round(tb, 1), Gflop=round(2*ops/1e9), solve=round(time.time()-t, 1), res=float('%.1g' % res), volume=V, P=[float('%.6g' % x) for x in np.diag(P)], R=[float('%.6g' % x) for x in np.diag(R)], mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2), total=round(time.time()-t0, 1))
    print(json.dumps(row)); open(out, 'a').write(json.dumps(row)+'\n')
if __name__ == '__main__': main()
