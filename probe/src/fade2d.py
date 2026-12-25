"""2-D, at rest: a column of cells whose split has a strength theta in [0, 1], next to a refined region around a body.
theta = 1 is the lattice with the column split, theta = 0 the lattice without.  Between: the detail of the split cells
(their new nodal values minus the parent's interpolant) pays the added energy (1 - theta) / theta a(d, d), the parents' three
rows stay hard, the other nine combinations of the children's rows get the compliance (1 - theta) / theta c0.
args: seed out H m [form]"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as la
from bf import *
from jump2d import lift, box

Q = Quad(8)


def setup(H, regs, c, ang, off, form):
    n = int(round(12 / H))
    me = Mesh(n, n, regs, H); lift(me)
    return me, Sys(Pose(me, [polybody(c, ang, off)], 1.0, form), Q, {})


def detail(me, i, j0, j1):
    """G (new nodes x mesh nodes): value at a new node minus the parent's interpolant; parents = level-0 cells (i, j0..j1-1)"""
    rows, cols, vals, new = [], [], [], []
    for key, nid in me.nid.items():
        X, Y = key
        if not (4 * i <= X <= 4 * i + 4 and 4 * j0 <= Y <= 4 * j1) or (X % 2 == 0 and Y % 2 == 0):
            continue
        j = min((Y - 4 * j0) // 4, j1 - j0 - 1) + j0
        t, u = (X - 4 * i) / 4.0, (Y - 4 * j) / 4.0
        N = np.outer(q2(np.array(u))[0], q2(np.array(t))[0])          # [b, a]
        r = len(new); new.append(nid)
        rows.append(r); cols.append(nid); vals.append(1.0)
        for b in range(3):
            for a in range(3):
                if N[b, a] != 0:
                    rows.append(r); cols.append(me.nid[(4 * i + 2 * a, 4 * j + 2 * b)]); vals.append(-N[b, a])
    return np.array(new), (rows, cols, vals)


def fade(S, U, theta, i, j0, j1, mu=1.0, eig=False):
    me = S.M; nl = me.nl
    new, (r, c, v) = detail(me, i, j0, j1)
    nn = len(new)
    G = sp.csr_matrix((v, (r, c)), shape=(nn, S.nd // 2))
    Gv = sp.kron(G, sp.eye(2), format='csr')
    newd = (2 * new[:, None] + np.arange(2)).ravel()
    Kdd = S.K[newd][:, newd].tocsc()
    # two-level coordinates: v = Hv S y; the new nodes' unknowns are the detail, scaled by sqrt(theta)
    Nm = sp.csr_matrix((sp.eye(S.nd // 2, format='csr')[new].T @ (sp.eye(S.nd // 2, format='csr')[new] - G)))
    Hv = sp.kron(sp.eye(S.nd // 2) + Nm, sp.eye(2), format='csr')
    sv = np.ones(S.nd); sv[newd] = np.sqrt(theta); Ss = sp.diags(sv)
    Pd = sp.coo_matrix(Kdd); Pd = sp.csr_matrix((Pd.data, (newd[Pd.row], newd[Pd.col])), shape=(S.nd, S.nd))
    A = (mu * (Ss @ Hv.T @ S.K @ Hv @ Ss) + (1 - theta) * mu * Pd).tocsr()
    Wm = np.zeros((3, 12)); kids = []
    for j in range(j0, j1):
        k4 = []
        for bb in range(2):
            for aa in range(2):
                n = me.id[(1, 2 * i + aa, 2 * j + bb)]
                assert S.p.far[n] and S.p.wet[n], 'a child of the column is within the weight of the body'
                k4.append((n, aa, bb))
        kids.append(k4)
    for q, (aa, bb) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        Wm[0, 3 * q] = 1.0
        Wm[1, 3 * q + 1] = 0.5; Wm[1, 3 * q] = (aa - 0.5) / 2
        Wm[2, 3 * q + 2] = 0.5; Wm[2, 3 * q] = (bb - 0.5) / 2
    Zm = la.null_space(Wm).T                                                # 9 x 12
    Tr = sp.lil_matrix(sp.eye(3 * nl)); soft = []
    blk = np.vstack([Wm, Zm])
    for k4 in kids:
        idx = np.concatenate([3 * n + np.arange(3) for n, _, _ in k4])
        for a_ in range(12):
            Tr[idx[a_], :] = 0
        for a_ in range(12):
            for b_ in range(12):
                Tr[idx[a_], idx[b_]] = blk[a_, b_]
        soft += list(idx[3:])
    Tr = Tr.tocsr()
    Bt = (Tr @ S.B).tocsr(); g = Tr @ (-(S.gpsi @ U))
    d = A.diagonal(); keep = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[keep]); Sd = sp.diags(sc)
    As = (Sd @ A[keep][:, keep] @ Sd).tocsc()
    act = np.repeat(S.p.wet, 3); act[3 * int(np.argmax(S.area))] = False
    rows = np.where(act)[0]
    B1 = (Bt @ Hv).tocsr()[rows][:, keep] @ Sd                               # rows at full strength: their norms set the rows' scale
    rn = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel())
    rows, rn = rows[rn > 0], rn[rn > 0]
    issoft = np.isin(rows, soft)
    rs = np.where(issoft, np.sqrt(theta), 1.0)
    on = rs > 0
    rows, rn, issoft, rs = rows[on], rn[on], issoft[on], rs[on]
    Bs = sp.diags(rs / rn) @ ((Bt @ Hv @ Ss).tocsr()[rows][:, keep] @ Sd)
    C = np.zeros(len(rows))
    if theta < 1:
        lu_d = spl.splu((mu * Kdd).tocsc())
        pos = {dd: k for k, dd in enumerate(newd)}
        for k in np.where(issoft)[0]:
            b = np.zeros(len(newd))
            row = Bt[rows[k]]
            for jj, vv in zip(row.indices, row.data):
                if jj in pos:
                    b[pos[jj]] = vv
            C[k] = (1 - theta) * (b @ lu_d.solve(b)) / rn[k] ** 2
    rhs = Ss @ (Hv.T @ (-mu * (U @ S.kpsi)))
    Km = sp.bmat([[As, Bs.T], [Bs, -sp.diags(C)]], format='csc')
    bb = np.concatenate([rhs[keep] * sc, g[rows] * rs / rn])
    lu = spl.splu(Km); x = lu.solve(bb)
    for _ in range(3):
        x = x + lu.solve(bb - Km @ x)
    res = float(np.abs(Km @ x - bb).max())
    y = np.zeros(S.nd); y[keep] = x[:len(keep)] * sc
    v = Hv @ (Ss @ y)
    lamt = np.zeros(3 * nl); lamt[rows] = x[len(keep):] * rs / rn
    lam = Tr.T @ lamt
    F = np.array([-(mu * (S.kpsi[cc] @ v + S.kpp[cc] @ U) + lam @ S.gpsi[:, cc]) for cc in range(2)])
    mis = Bt @ v - g
    hard = np.setdiff1d(rows, soft)
    out = dict(F=F.tolist(), res=res, hard=float(np.abs(mis[hard]).max()), softmis=float(np.abs(mis[np.array(soft)]).max()), dmax=float(np.abs(Gv @ v).max()), nnew=int(nn), nsoft=int(issoft.sum()))
    if eig:
        try:
            hi = spl.eigsh(As, k=1, which='LA', return_eigenvectors=False)[0]
            lo = spl.eigsh(As, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
            out['condA'] = float(hi / lo)
            Sc = (Bs @ spl.splu(As).solve(Bs.T.toarray())) + np.diag(C)
            ev = np.linalg.eigvalsh(0.5 * (Sc + Sc.T)); out['condS'] = float(ev[-1] / ev[0]); out['minS'] = float(ev[0])
        except Exception as e:
            out['eigerr'] = str(e)[:60]
    return out


def main(argv):
    seed, out, H, m = int(argv[0]), argv[1], float(argv[2]), int(argv[3])
    form = argv[4] if len(argv) > 4 else 'none'
    rg = np.random.default_rng(seed); R = 1.2
    ang, off = 2 * np.pi / 16 * np.arange(16) + rg.random() * 2 * np.pi, np.full(16, R)
    c = np.array([5.5, 5.5]) + rg.random(2)
    th = rg.random() * 2 * np.pi; U = np.array([np.cos(th), np.sin(th)])
    b = box(c, R, H, m)
    meA, SA = setup(H, [tuple(b)], c, ang, off, form)
    meB, SB = setup(H, [(b[0], b[1], b[2] + 1, b[3])], c, ang, off, form)
    FA = np.array(SA.drag(U)[0]); FB = np.array(SB.drag(U)[0]); nF = np.linalg.norm(FB)
    rec = dict(seed=seed, H=H, m=m, form=form, FA=FA.tolist(), FB=FB.tolist(), jump=float(np.linalg.norm(FB - FA) / nF), nkA=SA.nk, nkB=SB.nk, scan=[])
    print('seed %d H %g m %d  drag unsplit %.10f split %.10f  jump/F %.3e' % (seed, H, m, -FA @ U, -FB @ U, rec['jump']), flush=True)
    for t in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 0.999, 1.0):
        o = fade(SB, U, t, b[2], b[1], b[3], eig=(H >= 1 and t in (0.0, 1e-10, 1e-4, 0.1, 0.5, 0.9, 0.999, 1.0)))
        F = np.array(o['F'])
        o.update(theta=t, toA=float(np.linalg.norm(F - FA) / nF), toB=float(np.linalg.norm(F - FB) / nF), s=float((F - FA) @ (FB - FA) / ((FB - FA) @ (FB - FA))))
        rec['scan'].append(o)
        print('  theta %-7g  |F-unsplit|/F %.3e  |F-split|/F %.3e  share of the way %.6f  parent rows %.1e  child rows %.1e  detail %.1e  res %.0e  cond %s %s' % (
            t, o['toA'], o['toB'], o['s'], o['hard'], o['softmis'], o['dmax'], o['res'], '%.2e' % o['condA'] if 'condA' in o else '-', '%.2e' % o['condS'] if 'condS' in o else '-'), flush=True)
    json.dump(rec, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
