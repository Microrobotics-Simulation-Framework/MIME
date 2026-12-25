"""2-D with inertia: a body moves one coarse cell while a column's split comes in.  All arms on the lattice that has the
column split; the split's strength theta(t) is 1 always (fixed, the unchanged solve), 0 then 1 at once (snap), or rises
continuously (fade; fadeK adds the rate term to the soft rows).  Time stepping, old-field reading and force are the copied
prototype's (Motion.run), only the linear solve is replaced.
args: seed out H m form mu n arms"""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as la
from bf import *
from jump2d import box
from fade2d import detail


class Col:
    """what the column needs at one pose's system"""
    def __init__(s, S, i, j0, j1):
        me = S.M; nl = me.nl; s.S = S
        new, (r, c, v) = detail(me, i, j0, j1)
        ns = S.nd // 2
        G = sp.csr_matrix((v, (r, c)), shape=(len(new), ns))
        E = sp.eye(ns, format='csr')[new]
        s.Hv = sp.kron(sp.eye(ns) + E.T @ (E - G), sp.eye(2), format='csr')
        s.newd = (2 * new[:, None] + np.arange(2)).ravel()
        s.Kdd = S.K[s.newd][:, s.newd].tocsc(); s.Mdd = S.Ma[s.newd][:, s.newd].tocsc()
        Pd = sp.coo_matrix(s.Kdd); s.Pd = sp.csr_matrix((Pd.data, (s.newd[Pd.row], s.newd[Pd.col])), shape=(S.nd, S.nd))
        Wm = np.zeros((3, 12))
        for q, (aa, bb) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            Wm[0, 3 * q] = 1.0
            Wm[1, 3 * q + 1] = 0.5; Wm[1, 3 * q] = (aa - 0.5) / 2
            Wm[2, 3 * q + 2] = 0.5; Wm[2, 3 * q] = (bb - 0.5) / 2
        blk = np.vstack([Wm, la.null_space(Wm).T])
        Tr = sp.lil_matrix(sp.eye(3 * nl)); s.soft = []
        for j in range(j0, j1):
            idx = []
            for bb in range(2):
                for aa in range(2):
                    n = me.id[(1, 2 * i + aa, 2 * j + bb)]
                    assert S.p.far[n] and S.p.wet[n], 'a child of the column is within the weight of the body'
                    idx += [3 * n, 3 * n + 1, 3 * n + 2]
            for a_ in range(12):
                Tr[idx[a_], :] = 0
            for a_ in range(12):
                for b_ in range(12):
                    Tr[idx[a_], idx[b_]] = blk[a_, b_]
            s.soft += idx[3:]
        s.Tr = Tr.tocsr(); s.Bt = (s.Tr @ S.B).tocsr()

    def solve(s, rhs, g, rr, mu, theta, thold, kin):
        S = s.S; nl = S.M.nl; newd = s.newd
        sv = np.ones(S.nd); sv[newd] = np.sqrt(theta); Ss = sp.diags(sv)
        A0 = mu * S.K if rr == 0 else rr * S.Ma + mu * S.K
        A = (Ss @ s.Hv.T @ A0 @ s.Hv @ Ss + (1 - theta) * mu * s.Pd).tocsr()
        d = A.diagonal(); keep = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[keep]); Sd = sp.diags(sc)
        As = (Sd @ A[keep][:, keep] @ Sd).tocsc()
        act = np.repeat(S.p.wet, 3); act[3 * int(np.argmax(S.area))] = False
        rows = np.where(act)[0]
        B1 = (s.Bt @ s.Hv).tocsr()[rows][:, keep] @ Sd
        rn = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel())
        rows, rn = rows[rn > 0], rn[rn > 0]
        issoft = np.isin(rows, s.soft)
        rs = np.where(issoft, np.sqrt(theta), 1.0)
        on = rs > 0
        rows, rn, issoft, rs = rows[on], rn[on], issoft[on], rs[on]
        Bs = sp.diags(rs / rn) @ ((s.Bt @ s.Hv @ Ss).tocsr()[rows][:, keep] @ Sd)
        C = np.zeros(len(rows))
        if theta < 1:
            lk = spl.splu((mu * s.Kdd).tocsc()); lm = spl.splu(s.Mdd) if (kin and rr and theta > thold) else None
            pos = {dd: k for k, dd in enumerate(newd)}
            for k in np.where(issoft)[0]:
                b = np.zeros(len(newd)); row = s.Bt[rows[k]]
                for jj, vv in zip(row.indices, row.data):
                    if jj in pos:
                        b[pos[jj]] = vv
                c = (1 - theta) * (b @ lk.solve(b))
                if lm is not None:
                    kk = rr * (theta - thold) / (1 - theta) / (b @ lm.solve(b))
                    c = theta / (theta / c + kk)
                C[k] = c / rn[k] ** 2
        gt = s.Tr @ g
        Km = sp.bmat([[As, Bs.T], [Bs, -sp.diags(C)]], format='csc')
        bb = np.concatenate([(Ss @ (s.Hv.T @ rhs))[keep] * sc, gt[rows] * rs / rn])
        lu = spl.splu(Km); x = lu.solve(bb)
        for _ in range(2):
            x = x + lu.solve(bb - Km @ x)
        S.res = float(np.abs(Km @ x - bb).max())
        y = np.zeros(S.nd); y[keep] = x[:len(keep)] * sc
        v = s.Hv @ (Ss @ y)
        lamt = np.zeros(3 * nl); lamt[rows] = x[len(keep):] * rs / rn
        mis = s.Bt @ v - gt
        s.par = float(np.abs(mis[np.setdiff1d(rows, s.soft)]).max())
        S.nk = len(keep)
        return v, s.Tr.T @ lamt


class MotionF(Motion):
    def run2(s, t0, dt, nst, thfun, arm, col):
        """Motion.run with the solve replaced; arm: fixed (unchanged solve), snap, fade, fadeK, smoothK"""
        U = s.U; po = s.pose(t0); co = {n: np.zeros((len(po.gather(n)[0]), 2)) for n in np.where(po.wet)[0]}; Uo = np.zeros(2)
        rr = s.rho / dt; out = []; tho = thfun(t0)
        for k in range(1, nst + 1):
            t = t0 + k * dt
            p = s.pose(t); S = Sys(p, s.quad, s.cache)
            L, tot = s.oldload(S, po, co, Uo)
            i1U = np.outer(S.i1, U).ravel()
            rhs = rr * (L - i1U) - s.mu * (U @ S.kpsi); g = -(S.gpsi @ U)
            pp = sum(s.mesh.psil[n] @ S.element(n, s.cache, None)['M'][:9, :9] @ s.mesh.psil[n] if not s.mesh.psi1[n] else S.area[n] for n in np.where(p.wet)[0])
            th = thfun(t); par = 0.0
            if arm == 'fixed':
                v, lam = S.solve(rhs, g, rr, s.mu)
            else:
                C = Col(S, *col)
                v, lam = C.solve(rhs, g, rr, s.mu, th, tho, arm.endswith('K')); par = C.par
            vv = v.reshape(-1, 2)
            F = np.array([-(rr * (pp * U[c] + S.i1 @ vv[:, c] - tot[c]) + s.mu * (S.kpsi[c] @ v + S.kpp[c] @ U) + lam @ S.gpsi[:, c]) for c in range(2)])
            E = 0.5 * s.rho * float(v @ (S.Ma @ v))
            out.append(dict(k=k, t=t, F=F.tolist(), th=th, res=S.res, par=par, E=E, nwet=int(p.wet.sum())))
            co = s.coefs(p, v); po = p; Uo = U; tho = th
        return out


def main(argv):
    seed, out, H, m, form, mu, n = int(argv[0]), argv[1], float(argv[2]), int(argv[3]), argv[4], float(argv[5]), int(argv[6])
    arms = argv[7].split(',')
    rg = np.random.default_rng(seed); R = 1.2
    ang, off = 2 * np.pi / 16 * np.arange(16) + rg.random() * 2 * np.pi, np.full(16, R)
    c0 = np.array([5.5, 5.5]) + rg.random(2)
    b = box(c0, R, H, m)
    me = Mesh(int(round(12 / H)), int(round(12 / H)), [(b[0], b[1], b[2] + 1, b[3])], H)
    col = (b[2], b[1], b[3])
    sp_ = 1.0; T = H / sp_; dt = T / n
    ramp = lambda t: min(max((t / T - 0.25) / 0.5, 0.0), 1.0)
    TH = dict(snap=lambda t: 1.0 if t / T >= 0.5 - 1e-12 else 0.0, fade=ramp, fadeK=ramp, smoothK=lambda t: ramp(t) ** 2 * (3 - 2 * ramp(t)), fixed=lambda t: 1.0, one=lambda t: 1.0)
    rec = dict(seed=seed, H=H, m=m, form=form, mu=mu, n=n, dt=dt, runs={})
    nin = n // 2                                         # run-in of half a cell from rest before the window
    for arm in arms:
        tt = time.time()
        mo = MotionF(me, (ang, off), c0, np.array([sp_, 0.0]), 1.0, mu, form)
        rec['runs'][arm] = mo.run2(-nin * dt, dt, nin + n, TH[arm], arm, col)
        r = rec['runs'][arm]
        print('seed %d mu %g n %d %-8s steps %d  largest residual %.0e  parent rows %.1e  sec %.0f' % (seed, mu, n, arm, len(r), max(q['res'] for q in r), max(q['par'] for q in r), time.time() - tt), flush=True)
        json.dump(rec, open(out, 'w'))
    if 'fixed' in rec['runs']:
        Fb = np.array([q['F'][0] for q in rec['runs']['fixed']])[nin:]
        for arm in arms:
            if arm == 'fixed':
                continue
            D = np.array([q['F'][0] for q in rec['runs'][arm]])[nin:] - Fb
            print('seed %d mu %g n %d %-8s  D = F - F_fixed, over |F| %.3e:  largest change a step %.3e  largest second difference %.3e  D at the end %.3e' % (
                seed, mu, n, arm, abs(Fb).mean(), np.abs(np.diff(D)).max() / abs(Fb).mean(), np.abs(np.diff(D, 2)).max() / abs(Fb).mean(), abs(D[-1]) / abs(Fb).mean()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
