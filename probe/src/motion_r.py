"""motion2d.py with the rate term of the soft rows changed in one place: a factor f on its rate, another ramp, or the
rows' compliance with all other rows held (matrix, mass only) in place of the diagonal estimate.  Nothing else differs.
args: seed out H m form mu n arms        arm = method_ramp: k<f>, true, fade, fixed ; ramps lin, c1, flat
or:   rates seed H m form                (prints the ratio true / assumed compliance of the soft rows, no motion)"""
import sys, json, time, math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as la
from bf import *
from jump2d import box
import motion2d
from motion2d import Col, MotionF


def ramp(kind, x):
    x = min(max(x, 0.0), 1.0)
    if kind == 'lin' or x in (0.0, 1.0): return x
    if kind == 'c1': return x * x * (3 - 2 * x)
    a, b = math.exp(-1 / x), math.exp(-1 / (1 - x))
    return a / (a + b)


def rows_of(C):
    S = C.S
    act = np.repeat(S.p.wet, 3); act[3 * int(np.argmax(S.area))] = False
    return np.where(act)[0]


def compliances(C):
    """soft rows' compliance in the mass norm: with every other row held (matrix), and the diagonal estimate"""
    S = C.S
    Mh = (C.Hv.T @ S.Ma @ C.Hv).tocsr(); d = Mh.diagonal(); keep = np.where((d > 0) & S.ok)[0]
    rows = rows_of(C); soft = np.array([r for r in rows if r in set(C.soft)]); hard = np.setdiff1d(rows, soft)
    B = (C.Bt @ C.Hv).tocsr()[:, keep]
    sc = 1 / np.sqrt(d[keep]); Sd = sp.diags(sc)
    lu = spl.splu((Sd @ Mh[keep][:, keep] @ Sd).tocsc()); B = (B @ Sd).tocsr()
    Bs, Bh = B[soft].toarray(), B[hard]
    nrm = np.sqrt(np.asarray(Bh.multiply(Bh).sum(1)).ravel()); ok = nrm > 0; Bh = (sp.diags(1 / nrm[ok]) @ Bh[ok]).toarray()
    X, Y = lu.solve(Bs.T), lu.solve(Bh.T)
    G = Bh @ Y; w, V = np.linalg.eigh((G + G.T) / 2); g = w > 1e-11 * w[-1]          # dependent hard rows are dropped
    Z = (V[:, g] / np.sqrt(w[g])).T @ (Bh @ X)
    T = Bs @ X - Z.T @ Z; T = (T + T.T) / 2
    lm = spl.splu(C.Mdd); pos = {dd: k for k, dd in enumerate(C.newd)}; D = np.zeros(len(soft))
    for q, r in enumerate(soft):
        b = np.zeros(len(C.newd)); row = C.Bt[r]
        for jj, vv in zip(row.indices, row.data):
            if jj in pos: b[pos[jj]] = vv
        D[q] = b @ lm.solve(b)
    return soft, T, D


class ColR(Col):
    f = 1.0; true = False

    def solve(s, rhs, g, rr, mu, theta, thold, kin):
        if not (kin and rr and thold < theta < 1):
            return Col.solve(s, rhs, g, rr, mu, theta, thold, False)
        if not s.true:                       # the factor f enters only the rate: the old strength is moved to give f times the rise
            return Col.solve(s, rhs, g, rr, mu, theta, theta - s.f * (theta - thold), True)
        soft, T, D = compliances(s)
        lk = spl.splu((mu * s.Kdd).tocsc()); pos = {dd: k for k, dd in enumerate(s.newd)}; c0 = np.zeros(len(soft))
        for q, r in enumerate(soft):
            b = np.zeros(len(s.newd)); row = s.Bt[r]
            for jj, vv in zip(row.indices, row.data):
                if jj in pos: b[pos[jj]] = vv
            c0[q] = b @ lk.solve(b)
        al = rr * (theta - thold)
        Cm = (1 - theta) * theta * T @ np.linalg.inv(theta * (T / c0[:, None]) + al * np.eye(len(soft)))
        Cm = (Cm + Cm.T) / 2
        return s.solve_matrix(rhs, g, rr, mu, theta, soft, Cm)

    def solve_matrix(s, rhs, g, rr, mu, theta, softr, Cm):
        """Col.solve with a matrix compliance Cm on the soft rows"""
        S = s.S; nl = S.M.nl; newd = s.newd
        sv = np.ones(S.nd); sv[newd] = np.sqrt(theta); Ss = sp.diags(sv)
        A = (Ss @ s.Hv.T @ (rr * S.Ma + mu * S.K) @ s.Hv @ Ss + (1 - theta) * mu * s.Pd).tocsr()
        d = A.diagonal(); keep = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[keep]); Sd = sp.diags(sc)
        As = (Sd @ A[keep][:, keep] @ Sd).tocsc(); rows = rows_of(s)
        B1 = (s.Bt @ s.Hv).tocsr()[rows][:, keep] @ Sd
        rn = np.sqrt(np.asarray(B1.multiply(B1).sum(1)).ravel()); rows, rn = rows[rn > 0], rn[rn > 0]
        issoft = np.isin(rows, s.soft); rs = np.where(issoft, np.sqrt(theta), 1.0)
        assert np.array_equal(rows[issoft], softr)
        Bs = sp.diags(rs / rn) @ ((s.Bt @ s.Hv @ Ss).tocsr()[rows][:, keep] @ Sd)
        w = np.where(issoft)[0]; Cf = Cm / np.outer(rn[w], rn[w])
        I, J = np.meshgrid(w, w, indexing='ij')
        Cs = sp.csr_matrix((Cf.ravel(), (I.ravel(), J.ravel())), shape=(len(rows), len(rows)))
        gt = s.Tr @ g
        Km = sp.bmat([[As, Bs.T], [Bs, -Cs]], format='csc')
        bb = np.concatenate([(Ss @ (s.Hv.T @ rhs))[keep] * sc, gt[rows] * rs / rn])
        lu = spl.splu(Km); x = lu.solve(bb)
        for _ in range(2): x = x + lu.solve(bb - Km @ x)
        S.res = float(np.abs(Km @ x - bb).max())
        y = np.zeros(S.nd); y[keep] = x[:len(keep)] * sc; v = s.Hv @ (Ss @ y)
        lamt = np.zeros(3 * nl); lamt[rows] = x[len(keep):] * rs / rn
        mis = s.Bt @ v - gt; s.par = float(np.abs(mis[np.setdiff1d(rows, s.soft)]).max()); S.nk = len(keep)
        return v, s.Tr.T @ lamt


def setup(seed, H, m):
    rg = np.random.default_rng(seed); R = 1.2
    ang, off = 2 * np.pi / 16 * np.arange(16) + rg.random() * 2 * np.pi, np.full(16, R)
    c0 = np.array([5.5, 5.5]) + rg.random(2); b = box(c0, R, H, m)
    me = Mesh(int(round(12 / H)), int(round(12 / H)), [(b[0], b[1], b[2] + 1, b[3])], H)
    return me, ang, off, c0, (b[2], b[1], b[3])


def main(a):
    if a[0] == 'rates':
        seed, H, m, form = int(a[1]), float(a[2]), int(a[3]), a[4]
        me, ang, off, c0, col = setup(seed, H, m)
        mo = MotionF(me, (ang, off), c0, np.array([1.0, 0.0]), 1.0, 1.0, form)
        for t in (0.3, 0.5, 0.75):
            S = Sys(mo.pose(t * H), mo.quad, mo.cache); C = Col(S, *col); soft, T, D = compliances(C)
            ev = np.linalg.eigvalsh(T / np.sqrt(np.outer(D, D)))
            print(json.dumps(dict(seed=seed, t=t, nsoft=len(soft), cells=col[2] - col[1], r=[float('%.4g' % v) for v in ev])), flush=True)
        return
    seed, out, H, m, form, mu, n = int(a[0]), a[1], float(a[2]), int(a[3]), a[4], float(a[5]), int(a[6]); arms = a[7].split(',')
    me, ang, off, c0, col = setup(seed, H, m)
    T = H; dt = T / n; nin = n // 2; rec = dict(seed=seed, H=H, m=m, form=form, mu=mu, n=n, runs={}); motion2d.Col = ColR
    for arm in arms:
        tt = time.time(); me_, _, kind = arm.partition('_')
        ColR.true = me_ == 'true'; ColR.f = float(me_[1:]) if me_[0] == 'k' else 1.0
        kin = 'xK' if me_ == 'true' or me_[0] == 'k' else ('fixed' if arm == 'fixed' else 'x')
        th = (lambda t: 1.0) if arm == 'fixed' else ((lambda t: 1.0 if t / T >= 0.5 - 1e-12 else 0.0) if arm == 'snap' else (lambda t, kind=kind: ramp(kind, (t / T - 0.25) / 0.5)))
        mo = MotionF(me, (ang, off), c0, np.array([1.0, 0.0]), 1.0, mu, form)
        r = mo.run2(-nin * dt, dt, nin + n, th, kin, col)
        rec['runs'][arm] = [q['F'][0] for q in r][nin:]
        F = np.array(rec['runs'][arm]); Fb = np.array(rec['runs']['fixed']); mF = abs(Fb).mean(); D = F - Fb
        o = dict(seed=seed, mu=mu, n=n, arm=arm, spike=float(np.abs(np.diff(D)).max() / mF), at=float((np.argmax(np.abs(np.diff(D))) + 2) / n),
                 base=float(np.abs(np.diff(Fb)).max() / mF), last=float(np.abs(np.diff(D))[int(0.70 * n):int(0.80 * n)].max() / mF),
                 res=max(q['res'] for q in r), par=max(q['par'] for q in r), sec=round(time.time() - tt))
        print(json.dumps(o), flush=True); json.dump(rec, open(out, 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
