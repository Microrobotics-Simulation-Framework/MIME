"""Bound from below for slow flow (and one step from rest) round bodies with flat faces, in a closed room.
Each cell knows the true speed only by moments (faces: 1,s,t,(st); inside: 1,x,y,z,..). The true slopes' projection on a space Q
(Raviart-Thomas of second order) follows from these moments alone by parts, so its energy is at most the true one; the divergence's moments of
the true flow are nought. Least energy over ALL moments with these rules <= true energy. Inertia: inside moments' energy <= true.
Bricks (straight, quarter by mirrors) and tetrahedra (any pose). Divergence held by multipliers with a price."""
import numpy as np, sys, json, time, scipy.sparse as sp, resource
from numpy.polynomial.legendre import leggauss
S3 = np.sqrt(3.)
def graded(a, b, n, q0, q1):
    t = np.linspace(0, 1, n + 1)
    if q0 > 1 and q1 > 1: s = np.where(t < .5, .5*(2*t)**q0, 1 - .5*(2*(1 - t))**q1)
    elif q0 > 1: s = t**q0
    elif q1 > 1: s = 1 - (1 - t)**q1
    else: s = t
    return a + (b - a)*s
def brick_ref():
    """on [-1,1]^3: Q parts q_x in (2,1,1) etc.; cell moments (1,1,1), faces (1,1). Legendre, mean square 1."""
    P = lambda k, x: [1 + 0*x, S3*x, np.sqrt(5.)*(3*x*x - 1)/2][k]; dP = lambda k, x: [0*x, S3 + 0*x, np.sqrt(5.)*3*x][k]
    t, w = leggauss(4); w = w/2; cm = [(i, j, k) for i in range(2) for j in range(2) for k in range(2)]; fm = [(i, j) for i in range(2) for j in range(2)]
    parts = []                                   # for each axis: list of functions, B matrix (12, 24+8) in units: B = 1/h * (.)
    for d in range(3):
        o = [e for e in range(3) if e != d]; B = np.zeros((12, 32)); n = 0
        for kd in range(3):
            for a, b in fm:
                for s, sg in ((0, -1.), (1, 1.)):   # face 2d+s, mean of q.n u over the face x area; /V -> 1/(2h)
                    B[n, 4*(2*d + s) + fm.index((a, b))] += sg*P(kd, sg)/2
                for c, m in enumerate(cm):       # - int u dq/dx : mean over the cell of dP_kd * P_m(d)
                    if m[o[0]] == a and m[o[1]] == b: B[n, 24 + c] -= (w*dP(kd, t)*P(m[d], t)).sum()
                n += 1
        parts.append(B)
    Dv = []                                      # mean over the cell of r * d_d u_d, r in (1,1,1)
    for d in range(3):
        o = [e for e in range(3) if e != d]; D = np.zeros((8, 32))
        for c, m in enumerate(cm):
            for s, sg in ((0, -1.), (1, 1.)): D[c, 4*(2*d + s) + fm.index((m[o[0]], m[o[1]]))] += sg*P(m[d], sg)/2
            for c2, m2 in enumerate(cm):
                if m2[o[0]] == m[o[0]] and m2[o[1]] == m[o[1]]: D[c, 24 + c2] -= (w*dP(m[d], t)*P(m2[d], t)).sum()
        Dv.append(D)
    return parts, Dv
def bricks(o):
    n, g, H, W, q = o['n'], o['g'], o.get('H', 5.), o.get('W', 3.), o.get('q', 2.5); bx, bz = o.get('bx', 1.), o.get('bz', 1.); nf = o.get('nf', max(2, n//2)); no = o.get('no', n)
    x = np.concatenate([graded(0, bx, n, 1, q), graded(bx, W, no, q, 1)[1:]]); nz = o.get('nz', max(2, int(round(2*n*bz))))
    z = np.concatenate([graded(0, g, nf, o['qf'], o['qf']) if 'qf' in o else graded(0, g, nf, q if (g > .2 and not o.get('mid')) else 1, q if nf > 3 else 1), graded(g, g + 2*bz, nz, q, q)[1:], graded(g + 2*bz, H, no, q, 1)[1:]])
    if o.get('mid'): z = np.concatenate([graded(0, g, nf, 1, o.get('qf', q)), z[nf + 1:]])
    X = [x, x, z]; cz = g + bz; N = [len(a) - 1 for a in X]; C = [(a[1:] + a[:-1])/2 for a in X]; h = [np.diff(a)/2 for a in X]
    I, J, K = [a.ravel() for a in np.meshgrid(*[np.arange(k) for k in N], indexing='ij')]
    solid = (C[0][I] < bx) & (C[1][J] < bx) & (abs(C[2][K] - cz) < bz); I, J, K = I[~solid], J[~solid], K[~solid]; nc = len(I); nx, ny, nz = N
    F0 = lambda i, j, k: (i*ny + j)*nz + k; n0 = (nx + 1)*ny*nz; F1 = lambda i, j, k: n0 + (i*(ny + 1) + j)*nz + k; n1 = n0 + nx*(ny + 1)*nz; F2 = lambda i, j, k: n1 + (i*ny + j)*(nz + 1) + k
    fc = np.stack([F0(I, J, K), F0(I + 1, J, K), F1(I, J, K), F1(I, J + 1, K), F2(I, J, K), F2(I, J, K + 1)], 1); u, inv = np.unique(fc, return_inverse=True); fc = inv.reshape(-1, 6)
    hh = np.stack([h[0][I], h[1][J], h[2][K]], 1); cc = np.stack([C[0][I], C[1][J], C[2][K]], 1); V = 8*hh.prod(1)
    parts, Dv = brick_ref(); Ks = sum(np.einsum('n,ni,nj->nij', V/hh[:, d]**2, np.ones((nc, 1)), np.ones((nc, 1)))*(parts[d].T @ parts[d]) for d in range(3))
    D = np.zeros((nc, 8, 3, 32))
    for d in range(3): D[:, :, d] = Dv[d]/hh[:, d, None, None]
    # face moments of linear fields: value at centre and slopes
    ce = np.zeros((len(u), 3)); sl = np.zeros((len(u), 4, 3))      # u = c + G.(x-ce): moments = c*[1,0,0,0] + G.sl
    for d in range(3):
        oo = [e for e in range(3) if e != d]
        for s, sg in ((0, -1), (1, 1)):
            f = fc[:, 2*d + s]; y = cc.copy(); y[:, d] += sg*hh[:, d]; ce[f] = y; sl[f, 1, oo[1]] = hh[:, oo[1]]/S3; sl[f, 2, oo[0]] = hh[:, oo[0]]/S3
    return dict(Ks=Ks, D=D, V=V, fc=fc, kf=4, kc=8, ce=ce, sl=sl, nf=len(u), q1=1.)
def tets(P, T):
    T = np.sort(T, 1); nt = len(T); FACE = np.array([(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]); X = P[T]; fa = T[:, FACE]
    key = fa.reshape(-1, 3); nP = len(P); k = (key[:, 0]*nP + key[:, 1])*nP + key[:, 2]; u, fi, inv = np.unique(k, return_index=True, return_inverse=True); fc = inv.reshape(-1, 4); nf = len(u)
    J = (X[:, 1:] - X[:, :1]).transpose(0, 2, 1); det = np.linalg.det(J); V = abs(det)/6; cen = X.mean(1); L = V**(1/3)
    Gi = np.linalg.inv(np.concatenate([X.transpose(0, 2, 1), np.ones((nt, 1, 4))], 1)); gl = Gi[:, :, :3]      # slopes of lambda
    # volume rule: degree 4 by collapsed Gauss
    t, w = leggauss(4); t = (t + 1)/2; w = w/2; a, b, c = np.meshgrid(t, t, t, indexing='ij'); Wq = (np.einsum('i,j,k->ijk', w, w, w)*(1 - a)**2*(1 - b)*6).ravel()
    lq = np.stack([a, (1 - a)*b, (1 - a)*(1 - b)*c], -1).reshape(-1, 3); lq = np.concatenate([1 - lq.sum(1, keepdims=True), lq], 1)
    a, b = np.meshgrid(t, t, indexing='ij'); Wf = (np.einsum('i,j->ij', w, w)*(1 - a)*2).ravel(); lf = np.stack([a, (1 - a)*b], -1).reshape(-1, 2); lf = np.concatenate([1 - lf.sum(1, keepdims=True), lf], 1)
    ph = np.stack([1 + 0*lf[:, 0], np.sqrt(18.)*(lf[:, 0] - 1/3), np.sqrt(24.)*(lf[:, 1] - 1/3 + .5*(lf[:, 0] - 1/3))], 1)
    # cell moments: orthonormal P1 in lambda (same for all cells)
    R = np.concatenate([np.ones((len(lq), 1)), lq[:, :3]], 1); Gm = np.einsum('qi,qj,q->ij', R, R, Wq); Lc = np.linalg.inv(np.linalg.cholesky(Gm)); pc = R @ Lc.T     # (q,4)
    dpc = np.einsum('ij,njd->nid', Lc[:, 1:], gl[:, :3])                      # slopes (n,4,3), constant
    def Q(y):                                                  # y = (x-cen)/L (n,q,3) -> (n,q,15,3), and its divergence x L
        n_, q_ = y.shape[:2]; r = np.concatenate([np.ones((n_, q_, 1)), y], 2); o = np.zeros((n_, q_, 15, 3)); dv = np.zeros((n_, q_, 15))
        for d in range(3): o[:, :, 4*d:4*d + 4, d] = r; dv[:, :, 4*d + 1 + d] = 1
        for d in range(3): o[:, :, 12 + d] = y*y[:, :, d:d + 1]; dv[:, :, 12 + d] = 4*y[:, :, d]
        return o, dv
    Ks = np.zeros((nt, 16, 16)); D = np.zeros((nt, 4, 3, 16)); CH = 4000
    nrm = np.zeros((nt, 4, 3)); ar = np.zeros((nt, 4))
    for f in range(4): m = -gl[:, f]; q_ = np.linalg.norm(m, axis=1); nrm[:, f] = m/q_[:, None]; ar[:, f] = 3*V*q_
    for s in range(0, nt, CH):
        e = slice(s, min(nt, s + CH)); y = (np.einsum('qa,nad->nqd', lq, X[e]) - cen[e, None])/L[e, None, None]; q, dv = Q(y); G = np.einsum('nqid,nqjd,q->nij', q, q, Wq)
        B = np.zeros((len(y), 15, 16)); B[:, :, 12:] = -np.einsum('nqi,qc,q->nic', dv, pc, Wq)/L[e, None, None]
        for f in range(4):
            yf = (np.einsum('qa,nad->nqd', lf, X[e][:, FACE[f]]) - cen[e, None])/L[e, None, None]; qn = np.einsum('nqid,nd->nqi', Q(yf)[0], nrm[e, f]); r = ar[e, f]/V[e]
            B[:, :, 3*f:3*f + 3] = np.einsum('nqi,qm,q,n->nim', qn, ph, Wf, r)
            lam = np.zeros((len(lf), 4)); lam[:, FACE[f]] = lf; pcf = np.concatenate([np.ones((len(lf), 1)), lam[:, :3]], 1) @ Lc.T
            D[e, :, :, 3*f:3*f + 3] = np.einsum('qi,qm,q,nd,n->nidm', pcf, ph, Wf, nrm[e, f], r)
        D[e][:, :, :, 12] -= dpc[e]                            # - mean(u . grad r): grad r constant -> only the first moment (pc0 = 1)
        Ks[e] = np.einsum('nia,nib,n->nab', B, np.linalg.solve(G, B), V[e])
    Xf = P[key[fi]]; ce = Xf.mean(1); sl = np.zeros((nf, 3, 3)); sl[:, 1:] = np.einsum('qm,qa,q,nad->nmd', ph[:, 1:], lf, Wf, Xf)
    return dict(Ks=Ks, D=D, V=V, fc=fc, kf=3, kc=4, ce=ce, sl=sl, nf=nf, q1=1.)
def solve(m, fix, c, G, a0=0., r=1e6, its=3, keep=False):
    """fix (nf,3) told; fields c+G.(x) : c (nl,3), G (nl,3,3) at told faces where tell (nf). returns energy matrix, residual"""
    import pypardiso
    kf, kc, nc, nf = m['kf'], m['kc'], len(m['V']), m['nf']; nF = m['fc'].shape[1]; nl = len(c); ns = nF*kf + kc; V = m['V']
    Ks = m['Ks'].copy(); i = np.arange(nF*kf, ns)
    if a0: Ks[:, i, i] += a0*V[:, None]
    D = m['D'].reshape(nc, -1, 3*ns); K0 = np.zeros((nc, 3*ns, 3*ns))
    for d in range(3): K0[:, d*ns:(d + 1)*ns, d*ns:(d + 1)*ns] = Ks
    KK = K0 + r*np.einsum('nia,nib,n->nab', D, D, V); f = np.concatenate([d*ns + np.arange(nF*kf) for d in range(3)]); ci = np.setdiff1d(np.arange(3*ns), f)
    Kcc = KK[:, ci[:, None], ci]; Kcf = KK[:, ci[:, None], f]; Y = np.linalg.solve(Kcc, Kcf); S = KK[:, f[:, None], f] - np.einsum('nca,ncb->nab', Kcf, Y); S = (S + S.transpose(0, 2, 1))/2
    ld = (3*kf*m['fc'][:, None, :, None] + kf*np.arange(3)[None, :, None, None] + np.arange(kf)).reshape(nc, -1); nd = 3*kf*nf
    told = np.zeros((nd, nl)); y = m['ce']
    for l in range(nl):
        v = np.zeros((nf, 3, kf)); v[:, :, 0] = c[l] + y @ G[l].T; v += np.einsum('dj,nmj->ndm', G[l], m['sl'])*(np.arange(kf) > 0); told[:, l] = (v*m['tell'][:, None, None]).ravel()
    fx = np.repeat(fix.ravel(), kf); told[~fx] = 0; fr = np.flatnonzero(~fx); num = -np.ones(nd, int); num[fr] = np.arange(len(fr)); ln = num[ld]; w = 3*nF*kf
    a = np.repeat(ln, w, 1).ravel(); b = np.tile(ln, (1, w)).ravel(); ok = (a >= 0) & (b >= a); A = sp.csr_matrix((S.ravel()[ok], (a[ok], b[ok])), (len(fr),)*2); del a, b, ok; A.sum_duplicates()
    ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(A); p = np.zeros((nc, D.shape[1], nl)); tl = told[ld]
    for it in range(its):
        gl = np.einsum('nia,nil,n->nal', D, p, V); gc = np.linalg.solve(Kcc, gl[:, ci]); rl = gl[:, f] - np.einsum('nca,ncl->nal', Kcf, gc) - S @ tl
        rhs = np.zeros((len(fr), nl)); q = ln.ravel() >= 0; np.add.at(rhs, ln.ravel()[q], rl.reshape(-1, nl)[q]); x = ps.solve(A, rhs); x = x.reshape(len(fr), nl)
        v = told.copy(); v[fr] += x; vf = v[ld]; vc = gc - Y @ vf; U = np.zeros((nc, 3*ns, nl)); U[:, f] = vf; U[:, ci] = vc; dv = np.einsum('nia,nal->nil', D, U); p = p - r*dv
    E = np.einsum('nal,nab,nbm->lm', U, K0, U); res = float(np.sqrt(np.einsum('nil,n->l', dv**2, V).max())); ps.free_memory(everything=True)
    out = E, res, len(fr)
    return out + (U,) if keep else out
NAMES = ['x', 'y', 'z', 'rx', 'ry', 'rz']
def motion(l, c0):
    k = NAMES.index(l); e = np.eye(3)
    if k < 3: return e[k], np.zeros((3, 3))
    w = e[k - 3]; W = np.cross(np.eye(3), w).T*-1.; W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); return -W @ c0, W
def straight(o):
    """quarter scene of a box (half widths bx, bx, bz) over a floor, or (mid) two facing boxes at gap 2g with the floor a mirror"""
    t0 = time.time(); m = bricks(o); g, bx, bz, W, H = o['g'], o.get('bx', 1.), o.get('bz', 1.), o.get('W', 3.), o.get('H', 5.); cz = g + bz; ce = m['ce']; tol = 1e-9; mid = bool(o.get('mid'))
    wall = (abs(ce[:, 0] - W) < tol) | (abs(ce[:, 1] - W) < tol) | (abs(ce[:, 2] - H) < tol) | ((ce[:, 2] < tol) & (not mid)); skin = (ce[:, 0] < bx + tol) & (ce[:, 1] < bx + tol) & (abs(ce[:, 2] - cz) < bz + tol); m['tell'] = skin
    out = {'o': o, 'cells': len(m['V'])}; PX = dict(z=1, x=-1, ry=-1, rz=-1); PY = dict(z=1, x=1, ry=1, rz=-1)
    for grp in (['z'], ['x', 'ry'], ['rz']):
        grp = [l for l in grp if l in o.get('loads', NAMES)]
        if not grp: continue
        fix = np.repeat((wall | skin)[:, None], 3, 1)
        for ax, P in ((0, PX), (1, PY)):
            on = abs(ce[:, ax]) < tol
            for d in range(3):
                if (d == ax) == (P[grp[0]] == 1): fix[on, d] = True
        if mid:
            on = ce[:, 2] < tol
            for d in range(3):
                if (d == 2) == (o['mid'] == 1): fix[on, d] = True      # mid 1: mirror (towards), -1: opposite (apart sliding)
        M = [motion(l, np.array([0, 0, cz])) for l in grp]; E, res, nd = solve(m, fix, np.array([a for a, _ in M]), np.array([b for _, b in M]), o.get('a', 0.)); E = 4*E
        for i, l in enumerate(grp):
            if l[0] == 'r': E[i, i] += 2*8*bx*bx*bz
            out[l] = float(E[i, i])
        if len(grp) == 2: out['x_ry'] = float(E[0, 1])
        out['div_' + grp[0]] = res
    out['n'] = nd; out['sec'] = round(time.time() - t0, 1); out['gib'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2); return out
def halve(P, T, mark):
    """longest side halved, spread until it fits; mark: cells to be cut at least once"""
    mark = mark.copy(); PR = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    while mark.any():
        T = np.sort(T, 1); E = np.stack([T[:, p] for p in PR], 1); n = len(P); k = E[:, :, 0].astype(np.int64)*n + E[:, :, 1]; l = np.linalg.norm(P[E[:, :, 0]] - P[E[:, :, 1]], axis=2)
        u, inv = np.unique(k, return_inverse=True); inv = inv.reshape(-1, 6); lu = np.zeros(len(u)); lu[inv] = l; rank = np.empty(len(u), int); rank[np.lexsort((np.arange(len(u)), np.round(lu, 10)))] = np.arange(len(u))
        best = np.argmax(rank[inv], 1); be = inv[np.arange(len(T)), best]; cnt = np.bincount(inv.ravel(), minlength=len(u)); own = np.bincount(be, minlength=len(u)); want = np.zeros(len(u), bool); want[be[mark]] = True
        good = want & (cnt == own); mark = mark | want[inv].any(1); split = good[be]; eu = np.flatnonzero(good); new = -np.ones(len(u), int); new[eu] = n + np.arange(len(eu)); P = np.concatenate([P, .5*(P[u[eu]//n] + P[u[eu] % n])])
        a = T[split].copy(); b = a.copy(); pr = np.array(PR)[best[split]]; m = new[be[split]]; r = np.arange(len(a)); a[r, pr[:, 1]] = m; b[r, pr[:, 0]] = m; T = np.concatenate([T[~split], a, b]); mark = np.concatenate([mark[~split], np.zeros(2*len(a), bool)])
    return P, T
def tilted(o):
    """cube in any pose (poses.py), all six motions; cells halved where the slopes bend most"""
    from poses import R, cen
    t0 = time.time(); g = o['g']; z = np.load('mesh.npz'); P, T = z[f"{o['pose']}_{g}_P"], z[f"{o['pose']}_{g}_T"].astype(np.int64); Rm, c0 = (R(o['pose']), np.array(cen(o['pose'], g))) if o['pose'][:4] != 'ball' else (R('c'), np.array([0, 0, g/2 + np.sqrt(3.)])); nl = 6
    M = [motion(l, c0) for l in NAMES]; C = np.array([a for a, _ in M]); G = np.array([b for _, b in M]); rows = []; sc = None
    while True:
        m = tets(P, T); ce = m['ce']; cnt = np.bincount(m['fc'].ravel(), minlength=m['nf']); bd = cnt == 1; q = abs((ce - c0) @ Rm); skin = bd & (q.max(1) < 1 + 1e-7); m['tell'] = skin; fix = np.repeat(bd[:, None], 3, 1)
        E, res, n, U = solve(m, fix, C, G, o.get('a', 0.), keep=True); ns = 16
        eta = np.zeros(len(T)); X = P[np.sort(T, 1)]; gl = np.linalg.inv(np.concatenate([X.transpose(0, 2, 1), np.ones((len(T), 1, 4))], 1))[:, :, :3]; w = 1/np.diag(E)
        for d in range(3): u = U[:, d*ns:(d + 1)*ns]; mg = -3*np.einsum('nfd,nfl->ndl', gl, u[:, [0, 3, 6, 9]]); eta += ((np.einsum('nal,nab,nbl->nl', u, m['Ks'], u) - m['V'][:, None]*(mg**2).sum(1))*w).sum(1)
        E = E + np.diag([0, 0, 0, 16., 16., 16.]); r = dict(pose=o['pose'], g=g, a=o.get('a', 0.), cells=len(T), n=n, div=res, E=np.round(E, 6).tolist(), sec=round(time.time() - t0, 1), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)); print(json.dumps(r), flush=True)
        if len(T)*1.8 > o['max']: return
        od = np.argsort(-eta); cs = np.cumsum(eta[od]); k = min(np.searchsorted(cs, .7*cs[-1]) + 1, int(.18*len(T))); mk = np.zeros(len(T), bool); mk[od[:k]] = True; P, T = halve(P, T, mk)
if __name__ == '__main__':
    for s in sys.argv[1:]:
        o = json.loads(s)
        if 'pose' in o: tilted(o)
        else: print(json.dumps(straight(o)), flush=True)
