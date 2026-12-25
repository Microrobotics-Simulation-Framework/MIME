import numpy as np, scipy.sparse as sp, time
import geo as G, place as Pl, space as Sp
from solve import System, rowdiag
import pbox
from front import cell_elements, cell_centres
OPT = dict(h=1.0, scale=1.0, rho=1.6, gamma=2.0, kappa=8.0, beta=0.125, K_max=7, qtol=1e-06, ng=8, mu=1.0, r=10000.0, stop=1e-10, spd=1, direct=0, lu=0)
FL = np.array([[2.0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 2]])

def dev(mu):
    return mu[:, None, None] * FL

class Frame:

    def __init__(f, pose, h):
        f.a = pose[2]
        f.o = np.array(pose[:2], float) * h
        c, s = (np.cos(f.a), np.sin(f.a))
        f.Q = np.array([[c, -s], [s, c]])

    def X(f, x):
        return np.asarray(x, float) @ f.Q - f.o

    def x(f, X):
        return (np.asarray(X) + f.o) @ f.Q.T

    def v(f, w):
        return np.asarray(w, float) @ f.Q

    def w(f, v):
        return np.asarray(v) @ f.Q.T

class Scene:

    def __init__(s, case, pose, opt):
        s.case, s.opt = (case, opt)
        f = s.f = Frame(pose, opt['h'])
        s.body = [dict(kind=B.get('kind', 'rigid'), curves=[G.turn(q, f.a, f.o) for z in B['curves'] for q in G.pieces(z)], c=f.X(B['c']) if 'c' in B else None) for B in case['bodies']]
        s.box, s.open = ([], [])
        for z in case['box']['curves']:
            q = G.pieces(z)[0]
            q = G.turn(q, f.a, f.o)
            side = z.side or ['wall'] * len(q)
            sd = case['box'].get('sides', {})
            s.box.append((q, np.array([sd.get(n, 'v') == 'v' for n in side])))
            s.open += [(n, q[i, 2:4], q[i, 4:6]) for i, n in enumerate(side) if sd.get(n, 'v') != 'v']
        Sp.CORNERS = [z for _, p, q in s.open for z in (p, q)]
        s.vw = f.v(case['box'].get('velocity', (0.0, 0.0)))
        s.rigid = [b for b, B in enumerate(s.body) if B['kind'] == 'rigid']
        s.soft = [b for b, B in enumerate(s.body) if B['kind'] != 'rigid']
        s.nr = len(s.rigid)
        z = np.concatenate([q for q, _ in s.box])
        e = np.array([G.ends(p) for p in z])
        s.lo, s.hi = (np.minimum(e[:, :2], e[:, 2:]).min(0), np.maximum(e[:, :2], e[:, 2:]).max(0))

    def geom(s, body=None, box=None):
        body = body or s.body
        cur, own = ([], [])
        k = {b: i for i, b in enumerate(s.rigid)}
        for b, B in enumerate(body):
            for q in B['curves']:
                cur.append((q, b))
                own.append(np.full(len(q), k.get(b, -1)))
        for q, v in box or s.box:
            cur.append((q, -2))
            own.append(np.where(v, s.nr, -1))
        g = Sp.Geom(cur, own, s.nr + 1)
        g.bodyof = np.array(s.rigid + [-9])
        return g

    def cells(s, body=None, box=None, ext=None):
        o = s.opt
        if 'split' in s.case:
            i0, i1 = np.floor(s.lo).astype(int), np.ceil(s.hi).astype(int)
            s.stop = dict(cells=0, levels=0, at=[])
            return [np.stack(np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1]), indexing='ij'), -1).reshape(-1, 2), np.array([(2 * a + i, 2 * b + j) for a, b in s.case['split'] for i in (0, 1) for j in (0, 1)])]
        body = body or s.body
        P, own = ([], [])
        for b, B in enumerate(body):
            for q in B['curves']:
                P.append(q)
                own += [b] * len(q)
        for q, v in box or s.box:
            P.append(q[v])
            own += [len(body)] * int(v.sum())
        q = o['scale']
        w = Pl.Wanted(np.concatenate(P), np.array(own), o['h'], int(o['K_max']), rho=o['rho'] / q, gamma=o['gamma'] / q, kappa=o['kappa'] / q, beta=o['beta'] * q)
        lo, hi = ext or (s.lo, s.hi)
        i0 = np.floor(lo / o['h'] - 1e-09).astype(int)
        i1 = np.ceil(hi / o['h'] + 1e-09).astype(int)
        C = w.cells(i0, *i1 - i0)
        s.stop = w.stop
        return C

    def lift(s, X, F, body=None, vw=None):
        body = body or s.body
        vw = s.vw if vw is None else vw
        sh, dsh = (F[2], F[3])
        N = len(X)
        T, dT = (np.zeros((N, 2, 3 * s.nr + 1)), np.zeros((N, 2, 2, 3 * s.nr + 1)))
        for i, b in enumerate(s.rigid):
            r = X - body[b]['c']
            j = 3 * i
            T[:, 0, j] = T[:, 1, j + 1] = sh[:, i]
            dT[:, 0, :, j] = dT[:, 1, :, j + 1] = dsh[:, i]
            T[:, 0, j + 2] = -r[:, 1] * sh[:, i]
            T[:, 1, j + 2] = r[:, 0] * sh[:, i]
            dT[:, 0, :, j + 2] = -r[:, 1:] * dsh[:, i]
            dT[:, 1, :, j + 2] = r[:, :1] * dsh[:, i]
            dT[:, 0, 1, j + 2] -= sh[:, i]
            dT[:, 1, 0, j + 2] += sh[:, i]
        if np.any(vw):
            T[:, :, -1] = sh[:, -1:] * vw
            dT[:, :, :, -1] = vw[None, :, None] * dsh[:, -1][:, None]
        return (T, dT)

    def ops(s, tree, g, X, W=None, leaf=None, mat=None, F=None, body=None, vw=None):
        W = np.ones(len(X)) if W is None else W
        od = None
        if leaf is None:
            leaf = tree.locate(X)
            od = np.argsort(leaf, kind='stable')
            X, W, leaf = (X[od], W[od], leaf[od])
            mat = None if mat is None else mat[od]
            F = None if F is None else tuple((f[od] for f in F))
        if mat is None:
            mat = g.mat(X)
        if F is None:
            F = g.fields(X, mat)
        o = Sp.Ops(tree, X, W, leaf, mat, F, *s.lift(X, F, body, vw))
        o.order = od
        o.open = s.open
        return o

    def at(s, tree, g, X, a, **k):
        o = s.ops(tree, g, X, **k)
        r = np.empty((len(X), 2))
        r[o.order] = o.val(a)
        return r

    def endload(s, tree, g):
        out = {}
        t, w = np.polynomial.legendre.leggauss(8)
        H = tree.h / 2 ** tree.K
        for n, p, q in s.open:
            d = q - p
            L = np.hypot(*d)
            br = [0.0, 1.0]
            for k in (0, 1):
                if abs(d[k]) > 1e-12:
                    j = np.arange(np.floor(min(p[k], q[k]) / H), np.ceil(max(p[k], q[k]) / H) + 1) * H
                    br += list((j - p[k]) / d[k])
            e = 2.0 ** (-np.arange(2, 26))
            br = np.unique(np.clip(np.r_[br, e, 1 - e], 0, 1))
            br = br[np.r_[True, np.diff(br) > 1e-13]]
            z = (0.5 * (br[1:] + br[:-1])[:, None] + 0.5 * np.diff(br)[:, None] * t).ravel()
            X = p + z[:, None] * d + 0.0
            W = (0.5 * np.diff(br)[:, None] * w).ravel() * L
            nn = np.array([-d[1], d[0]]) / L
            o = s.ops(tree, g, X, W, mat=np.full(len(X), -1))
            out[n] = o.tval(np.tile(nn, (len(X), 1)))
        return out

def o_rows(s, tr, g, o, lab):
    bx, parts, nat = Sp.WAY
    if not bx: return (*o.rows(lab), None)
    pb = pbox.Pieces(tr, g, o, lab, min(bx, 3))
    if bx == 4:
        q = pbox.Pieces(tr, g, o, lab, 2, basis=0)
        q.box, q.isown, q.nbit, q.nodd, q.oddA = pb.box, pb.isown, pb.nbit, pb.nodd, pb.oddA
        pb = q
    tr.box = pb.box
    pbox.patch(o)
    return (*(pb.rows(s, o, xy=parts != 2, vol=parts == 3) if parts else o.rows(lab)), pb)
def o_metric(B, m, d, free):
    if not Sp.WAY[2]: return sp.eye(B.shape[0]).tocsr(), m, 0.
    T, l = pbox.metric(B, d, free, B.shape[0] // 3)
    return T, np.ones(B.shape[0]), l
def lu(S, f, b, a0, shift=1e-14):
    import scipy.sparse.linalg as spl
    z0, rr, c = S.rhs(f, b, a0)
    K, G = (S.K, S.G)
    G1 = (sp.diags(1 / S.g) @ G).tocsr()
    n, m = (K.shape[0], G.shape[0])
    Am = sp.bmat([[K + shift * sp.eye(n), G1.T], [G1, -0.1 * shift * sp.eye(m)]]).tocsc()
    F = spl.splu(Am)
    q = np.r_[rr, c / S.g[:, None]]
    z = F.solve(q)
    for _ in range(2):
        z = z + F.solve(q - Am @ z)
    return S.back(z0.copy(), z[:n], z[n:] / S.g[:, None])

def static(case, pose, **kw):
    opt = {**OPT, **kw}
    t0 = time.time()
    s = Scene(case, pose, opt)
    g = s.geom()
    C = s.cells()
    tr = Sp.Tree(C, opt['h'])
    X, W, leaf, mat, F = Sp.quadrature(tr, g, opt['qtol'], int(opt['ng']))
    o = s.ops(tr, g, X, W, leaf, mat, F)
    mu = np.full(len(W), opt['mu'])
    t2 = time.time()
    B, m, pb = o_rows(s, tr, g, o, np.zeros(len(W), int))
    t3 = time.time()
    el = cell_elements(o, 0 * W, dev(mu))
    A = o.matrix(0 * W, dev(mu)) if opt['direct'] or opt['lu'] else None
    n2 = 2 * tr.n
    nU = o.nU
    src = case.get('source')
    q = src(s.f.x(X)) if src else np.zeros(len(W))
    end = s.endload(tr, g)
    f0 = np.zeros(n2 + nU)
    for n, v in end.items():
        f0 -= case.get('P_' + n, 0.0) * v
    b0 = o.rtest(q)
    names = list(case['motions'])
    U = np.zeros((nU, len(names)))
    U[-1] = 1.0
    for j, n in enumerate(names):
        for b, ((ux, uy), om) in case['motions'][n].items():
            i = s.rigid.index(b)
            U[3 * i:3 * i + 2, j] = s.f.v((ux, uy))
            U[3 * i + 2, j] = om
    fr = np.ones(n2 + nU, bool)
    fr[n2:] = False
    Tm, m, rl = o_metric(B, m, rowdiag(el[0], n2 + nU), fr)
    Br = B
    B, b0 = Tm @ B, Tm @ b0
    S = System(A, B, m, free=fr, rows=el)
    a0 = np.zeros((n2 + nU, len(names)))
    a0[n2:] = U
    f = np.tile(f0[:, None], (1, len(names)))
    b = np.tile(b0[:, None], (1, len(names)))
    S.xr = cell_centres(tr, leaf[o.r[0]][np.unique(o.r[1], return_index=True)[1]])
    t1 = time.time()
    sols = {}
    o.V = o.Gx = o.Gy = o.D = None
    if opt['direct']:
        sols['_direct'] = S.direct(f, b, a0)
    if opt['lu']:
        sols['_lu'] = lu(S, f, b, a0)
    if opt['spd']:
        sols[''] = S.spd(b, a0, f if end else None, r=opt['r'], stop=opt['stop'], rows=el)
    recs = [dict(h=opt['h'], pose=list(map(float, pose)), motion=n, levels=int(tr.K), K_max=int(opt['K_max']), unknowns=int(len(S.i)), rows=int(len(S.k)), points=int(len(W)), cells=[int(z) for z in np.diff(tr.off)], zeroed=o.zeroed, tiny=o.tiny, capped=s.stop['cells'], capped_levels=s.stop['levels'], capped_at=s.f.x(np.array(s.stop['at'])).tolist() if s.stop['at'] else [], area=float(W.sum()), spd=bool(opt['spd']), t_rows=round(t3 - t2, 2), boxed=len(pb.box) if pb else 0, odd=pb.nodd if pb else 0, odd_least=min(pb.oddA) if pb and pb.oddA else None, badbox=pb.nbad if pb else 0, bits=pb.nbit if pb else 0, row_least=rl, tinies=sorted(float(z) for z in (np.bincount(o.r[1], W[o.r[0]]) / (tr.h / 2.0 ** tr.lev[leaf[o.r[0]][np.unique(o.r[1], return_index=True)[1]]]) ** 2))[:4]) for n in names]
    for tag, (a, p) in sols.items():
        for r in recs:
            r['xmax' + tag] = float(abs(a[S.i] / S.sc[:, None]).max())
        R = S.react if tag == '' else f - A @ a - B.T @ p
        Fb = R[n2:]
        D = (S.e ** 2).sum(0) if tag == '' else np.einsum('ij,ij->j', a, A @ a)
        for j, r in enumerate(recs):
            for i, bd in enumerate(s.rigid):
                k = '' if i == 0 else str(i)
                r[f'F{k}{tag}'] = s.f.w(Fb[3 * i:3 * i + 2, j]).tolist()
                r[f'T{k}{tag}'] = float(Fb[3 * i + 2, j])
            for n, v in end.items():
                r[f'Q_{n}{tag}'] = float(v @ a[:, j])
            if not end and (not src):
                r['dissipation' + tag] = float(D[j])
                r['power' + tag] = float(-(U[:, j] @ Fb[:, j]))
            if src:
                r['q_total'] = float(W @ q)
            u = lambda x, j=j: s.f.w(s.at(tr, g, s.f.X(x), a[:, j]))
            if 'points' in case:
                V = sum_body(case, r['motion'], np.asarray(case['points']))
                r['ug' + tag] = (u(np.asarray(case['points'], float)) - V).tolist()
            r['_u' + tag] = u
    if opt['direct']:
        for r in recs:
            r['residual'] = S.res
    if opt['spd']:
        for r in recs:
            r['iters'], r['stop_reached'], r['least_pivot'] = (int(S.iters), bool(S.ok), float(S.least))
    S.free()
    t = time.time()
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1000000.0
    for r in recs:
        r['peak_GB'] = round(peak, 2)
        r['seconds'] = [round(t1 - t0, 1), round(t - t1, 1)]
    return (recs, dict(scene=s, tree=tr, geom=g, ops=o, A=A, B=B, Br=Br, sols=sols, pb=pb, S=S, Tm=Tm, end=end))

def sum_body(case, motion, x, b=0):
    U, Om = case['motions'][motion].get(b, ((0, 0), 0))
    r = x - case['bodies'][b]['c']
    return np.stack([U[0] - Om * r[:, 1], U[1] + Om * r[:, 0]], 1)
