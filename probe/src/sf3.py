"""F2's step (sf.py) with the element of law7.py and the time rule 1/16. rule 3: mean slopes + D x rest stiffness x (this change - last change), the same for the rate of the shape; rule 2: F2's share rule; rule 0: mean slopes alone. rg 2: whole-body momenta by end rates (as F2); rg 3: by the rule 1/16 too.
Printed each step: energy, store, both changes less outside work; passes; q (rate at which plain passes shrink an error, measured at the accepted step), qb X; the true residual after the last pass; `cells` = body's overall thickness (from its second moment; exact for a straight strip, blind to thin limbs) over the fluid cell; `say` names what is not in order: q, residual, store, rise, thin (under two cells across: errors over 5 % were seen there). Nothing printed enters the step.
One step for soft, stiff, graded, jointed and rigid bodies in a 2-D fluid. State of a body: centre c, angle th, momentum V, angular momentum L, scaled shape y and its rate b in the turning frame.
Order: half turn of b - solve (fluid at the end of the step, solid by its mean rate) - half turn - transport and carry of the fluid (unchanged rule, replaceable).
two = 1 (C2): shape by mean slopes; two = 0 (C): by end slopes. rg = 1: centre and spin by mean rates as well; rg = 0: by end rates; rg = 2: by end rates of the momenta, spin = momentum x mean of 1 / inertia. damp = 1: unresolved elastic waves take a share of the end slope (law.share). All stop conditions raise Stop with a name."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl, geo3 as geo, flu
from law7 import rot, D16
class Stop(RuntimeError): pass
def Rm(t): c, q = np.cos(t), np.sin(t); return np.array([[c, -q], [q, c]])
class Body:
    def __init__(s, S, c0): s.S = S; s.c = np.array(c0, float) + S.c0; s.th = 0.; s.y = np.zeros(2 * S.N); s.b = np.zeros(2 * S.N); s.V = np.zeros(2); s.L = 0.; s.Q = np.zeros(2 * S.N); s.P = S.zero(); s.dV = np.zeros(2); s.dL = 0.; s.Ir = s.I()
    def x(s): return s.c + s.S.r(s.y) @ Rm(s.th).T
    def I(s, y=None): r = s.S.r(s.y if y is None else y).ravel(); return float(r @ (s.S.M @ r))
    def vel(s): r = s.S.r(s.y); return s.V + (s.L / s.I() * rot(r) + s.S.s * s.b.reshape(-1, 2)) @ Rm(s.th).T
    def kin(s): return .5 * s.S.mass * float(s.V @ s.V) + .5 * s.L ** 2 / s.I() + .5 * s.S.s ** 2 * float(s.b @ (s.S.M @ s.b))
    def project(s, b):
        "rate -> a rate the body can have (rigid parts rigid), free of shift and turn; mass-orthogonal, so it can only lose energy"
        S = s.S; r = S.r(s.y)
        if S.parts: P = S.basis(r); b = P @ spl.spsolve((P.T @ S.M @ P).tocsc(), P.T @ (S.M @ b))
        q = b.reshape(-1, 2); q = q - S.w @ q / S.mass; a = rot(r).ravel(); return q.ravel() - a * float(a @ (S.M @ q.ravel())) / s.I()
    def setvel(s, u):
        "u: nodes' velocity in space"
        S = s.S; s.V = S.w @ u / S.mass; q = ((u - s.V) @ Rm(s.th)).ravel(); s.L = float(rot(S.r(s.y)).ravel() @ (S.M @ q)); s.b = s.project(q) / S.s if S.s else 0 * q
    def twist(s, t): s.b, s.Q = [(q.reshape(-1, 2) @ Rm(t).T).ravel() for q in (s.b, s.Q)]
    def store(s, rule, rg): return (s.S.store(s.P) + .5 * D16 * s.S.s ** 2 * float(s.Q @ (s.S.M @ s.Q)) if rule == 3 else 0.) + (.5 * D16 * (s.S.mass * float(s.dV @ s.dV) + s.dL ** 2 / s.Ir) if rg == 3 else 0.)
class Run:
    def __init__(s, bodies, box, h, dt, rho=1., mu=.05, start=None, two=1, rg=2, ring=.15, tie=1, part=.75, vac=0, push=None, tol=1e-11, itmax=60, acc=5, rule=3, nk=8):
        """push(run, i, rm, Qm, t): force a node in space on body i at its mean shape rm (outside forces and driven couples), or None; acc: length of the mixing of passes"""
        s.B, s.h, s.dt, s.rho, s.mu, s.two, s.rg, s.ring, s.tie, s.part, s.vac, s.push, s.tol, s.itmax, s.acc, s.rule = bodies, h, dt, rho, mu, two, rg, ring, tie, part, vac, push, tol, itmax, acc, rule; s.nk = nk; s.gv = D16 if rule == 3 else 0.; s.gm = D16 if rg == 3 else 0.; s.t = 0.; s.log = []; s.box = box; s.nx, s.ny = [int(round(q / h)) for q in box]; s.Es = 0.
        for b in bodies: b.setvel(start(b.x()))
        if not vac: m = s.m = s.mesh(); P = np.einsum('qa,tad->tqd', geo.LQ, m.P); L, E = geo.points(m.P, m.S, m.cell, m.A, h, geo.LQ, geo.WQ, start(P.reshape(-1, 2)).reshape(P.shape)); s.b, s.Es = rho * L, .5 * rho * E
        s.E = s.E0 = s.total(); s.St = 0.
    def total(s): return s.Es + sum(b.kin() + b.S.energy(b.y) for b in s.B)
    def mesh(s):
        Z = [b.x()[b.S.bnd] for b in s.B]
        try: return geo.Pair(Z, s.h, s.nx, s.ny, s.part, ring=s.ring * s.h) if len(Z) > 1 else geo.Mesh(Z[0], s.h, s.nx, s.ny, s.part, ring=s.ring * s.h)
        except AssertionError as e: raise Stop('collar: ' + str(e)[:60])
    def slope(s, S, y, y1, w, P, mat):
        try: return S.force(y, y1, s.two, mat, w, P)
        except np.linalg.LinAlgError: raise Stop('passes: an element at zero volume')
    def system(s, X, st, mat=True):
        """residual and matrix at the trial X = (shape rates of all bodies, then V, spin of each): st holds what is fixed in the step"""
        dt, B, nb, o = s.dt, s.B, len(s.B), st['o']; k, kr = (1 / (.5 + s.gv) if s.two else 1.), (1. if s.rg in (0, 2) else 1 / (.5 + s.gm)); mid = s.rg in (1, 3); R, M, PP, GG, AR = [], [], [], [], []; bt, U = X[:o[-1]], X[o[-1]:]; W = 0.; n3 = 3 * nb; smax = max(b.S.s for b in B); rU, dU = np.zeros(n3), np.zeros(n3); inf = []
        for i, b in enumerate(B):
            S = b.S; bm = bt[o[i]:o[i + 1]]; y1 = b.y + dt * bm; r0, r1 = S.r(b.y), S.r(y1); rm = (r0 + r1) / 2; I0, I1 = st['I'][i], b.I(y1); f, K = s.slope(S, b.y, y1, st["w"][i], b.P if s.rule == 3 else None, mat); Vh, om = U[3 * i:3 * i + 2], U[3 * i + 2]
            ka = .5 * (1 / I0 + 1 / I1) if s.rg else 1 / I0; Lh = om / ka; kL = 1 / (ka / 2 + s.gm / b.Ir) if mid else 1 / ka; dL = (om - ka * b.L + s.gm * b.dL / b.Ir) * kL; L1 = b.L + dL; P = (b.L ** 2 + L1 ** 2) / 2 if s.rg else L1 ** 2; ce = P / (I0 * I1) * (S.M @ rm.ravel())
            rU[3 * i:3 * i + 2] = kr * S.mass * (b.V - s.gm * b.dV - Vh); rU[3 * i + 2] = -dL; dU[3 * i:3 * i + 3] = kr * S.mass, kr * S.mass, kL; Rb = k * S.s ** 2 * (S.M @ (st['b'][i] - bm)) - dt * f + dt * S.s * ce
            if s.push:
                Qm = Rm(b.th + dt / 2 * om); p = s.push(s, i, rm, Qm, s.t + dt * (.5 if s.two else 1.))
                if p is not None: q = (p @ Qm).ravel(); to = float(rot(rm).ravel() @ q); rU[3 * i:3 * i + 2] += dt * p.sum(0); rU[3 * i + 2] += dt * to; Rb = Rb + dt * S.s * q; W += dt * (float(p.sum(0) @ Vh) + om * to + S.s * float(bm @ q))
            R.append(Rb); M.append(k * S.s ** 2 * S.M + dt * dt * K if mat else sp.csr_matrix((2 * S.N, 2 * S.N))); PP.append(S.basis(rm)); z = rm[S.bnd]; e = np.roll(z, -1, 0) - np.roll(z, 1, 0); q = np.zeros((S.N, 2)); q[S.bnd] = (S.s / smax if smax else 1.) * .5 * np.stack([e[:, 1], -e[:, 0]], 1); AR.append(q.ravel()); g = np.stack([np.tile([1., 0], S.N), np.tile([0, 1.], S.N), rot(r0).ravel()], 1); g = S.M @ g; GG.append(g / np.sqrt((g ** 2).sum(0))); inf.append((L1, y1))
        P = sp.block_diag(PP).tocsr(); R = np.concatenate(R); M = sp.block_diag(M).tocsr(); G = sl.block_diag(*GG); ar = np.concatenate(AR); ar = ar / np.sqrt((ar ** 2).sum()); T = st['T']; KbU = sp.csr_matrix((o[-1], n3)); KUU = np.diag(dU)
        if not s.vac: v = T @ X; q = s.gF - s.f.F @ v; R = R + st['Tb'].T @ q; rU = rU + st['TU'].T @ q; M = M + st['bFb']; KbU = st['bFU']; KUU = KUU + st['UFU']; G = np.c_[G, ar]
        return dict(R=R, rU=rU, M=(P.T @ M @ P).tocsr(), KbU=P.T @ KbU, KUU=KUU, P=P, G=G, W=W, inf=inf)
    def step(s):
        dt, B, nb = s.dt, s.B, len(s.B); Es0 = s.Es; N = [2 * b.S.N for b in B]; o = np.r_[0, np.cumsum(N)]; I = [b.I() for b in B]; E0, sv = s.E, [(b.b, b.V, b.L, b.y, b.Q) for b in B]; km0 = [b.kin() for b in B]; Ee0 = sum(b.S.energy(b.y) for b in B); w0 = [b.L / q for b, q in zip(B, I)]; c0, t0 = [b.c.copy() for b in B], [b.th for b in B]
        for b, w in zip(B, w0): b.twist(-dt * w * (1 if s.two else 2))
        St0 = s.St; qb = [b.S.bound(b.y, 1 / (.5 + s.gv), dt, b.P if s.rule == 3 else None) for b in B]; st = dict(w=[b.S.share(dt) if s.two and s.rule == 2 else None for b in B], o=o, I=I, b=[b.b - s.gv * b.Q for b in B], Q=[Rm(b.th) for b in B], T=None)
        if not s.vac:
            f = s.f = flu.Fluid(s.m, s.rho, s.mu, s.tie).setup(dt); bb = (f.Tr.T @ np.stack([np.bincount(f.D.ravel(), s.b[..., k].ravel(), f.N) for k in (0, 1)], 1)).T.ravel(); s.gF = f.load(bb); Tb, TU = [], []; nf = [len(b.S.bnd) for b in B]
            for i, b in enumerate(B): S = b.S; Q = st['Q'][i]; r = (S.r(b.y)[S.bnd]) @ Q.T; g = S.fd; k = np.arange(len(g)); q2 = sp.csr_matrix((np.ones(len(g)), (k, g)), (len(g), 2 * S.N)) @ sp.kron(sp.identity(S.N), Q); Tb.append(S.s * q2); a = np.zeros((len(g), 3)); a[0::2, 0] = 1; a[1::2, 1] = 1; a[:, 2] = rot(r).ravel(); TU.append(a)
            Tb, TU = sp.block_diag(Tb).tocsr(), sl.block_diag(*TU); st.update(Tb=Tb, TU=TU, T=sp.hstack([Tb, sp.csr_matrix(TU)]).tocsr(), bFb=(Tb.T @ sp.csr_matrix(f.F) @ Tb).tocsr(), bFU=sp.csr_matrix(Tb.T @ (f.F @ TU)), UFU=TU.T @ f.F @ TU)
        X = np.zeros(o[-1] + 3 * nb)                       # passes start from no change
        for i, b in enumerate(B): X[o[-1] + 3 * i:o[-1] + 3 * i + 3] = [*b.V, w0[i]]
        wall = lambda Y: [b.S.jmin(b.y + dt * Y[o[i]:o[i + 1]]) for i, b in enumerate(B)]; jo = wall(X); hist, H = [], []; scale = max(sum(km0) + (s.Es if not s.vac else 0.) + Ee0, 1e-300); ok = False
        for it in range(s.itmax):
            X = s.snap(X, o); q = s.system(X, st); P = q['P']; n = P.shape[1]; A = sp.bmat([[q['M'], q['KbU']], [q['KbU'].T, q['KUU']]]).tocsr(); d = A.diagonal(); d = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 1); D = sp.diags(d)
            C = d[:n, None] * (P.T @ q['G']); nc = np.sqrt((C ** 2).sum(0)); k = nc > 1e-12 * max(nc.max(), 1e-300); u_, s_, v_ = np.linalg.svd(C[:, k] / nc[k], full_matrices=False); j = s_ > 1e-9; C = np.r_[u_[:, j], np.zeros((3 * nb, j.sum()))]; vio = -(v_[j] / s_[j, None]) @ (q['G'][:, k].T @ X[:o[-1]] / nc[k])          # constraints on the total rates, made orthonormal
            K = sp.bmat([[D @ A @ D, sp.csr_matrix(C)], [sp.csr_matrix(C).T, None]]).tocsc(); lu = spl.splu(K); rhs = np.r_[d * np.r_[P.T @ q['R'], q['rU']], vio]; z = lu.solve(rhs); z = z + lu.solve(rhs - K @ z); z = d * z[:len(d)]; dX = np.r_[P @ z[:n], z[n:]]; e2 = float(z @ (A @ z))
            if not np.isfinite(e2): raise Stop('passes: not finite')
            scale = max(scale, abs(e2)) if it == 0 else scale; hist.append(np.sqrt(abs(e2) / scale)); Xn = X + dX
            if s.acc:                                      # mixing of the last passes
                H.append((Xn.copy(), dX)); H = H[-s.acc - 1:]
                if len(H) > 1: w = np.r_[np.sqrt(P.multiply(P) @ d[:n] ** -2.), 1 / d[n:]]; F = np.array([H[-1][1] - h[1] for h in H[:-1]]).T; Z = np.array([H[-1][0] - h[0] for h in H[:-1]]).T; Xn = Xn - Z @ np.linalg.lstsq(w[:, None] * F, w * dX, rcond=1e-10)[0]
            al = 1.
            while min(a / b for a, b in zip(wall(X + al * (Xn - X)), jo)) < .05:
                al /= 2
                if al < 1e-6: raise Stop('passes: an element at zero volume')
            H = H if al == 1 else []; X = X + al * (Xn - X); jo = wall(X)
            if hist[-1] < s.tol or (it > 6 and hist[-1] < 100 * s.tol and hist[-1] > .3 * hist[-2]): ok = True; break
        X = s.snap(X, o)
        if not ok:
            for b, q in zip(B, sv): b.b, b.V, b.L, b.y, b.Q = q
            raise Stop('passes: not settled in %d, last %.1e' % (s.itmax, hist[-1]))
        q = s.system(X, st); W = q['W']
        nd = len(d); vi = lambda q_, Y: -(v_[j] / s_[j, None]) @ (q_['G'][:, k].T @ Y[:o[-1]] / nc[k]); q0 = q; m = np.zeros(q['G'].shape[1])
        def back(q_, Y): z = lu.solve(np.r_[d * np.r_[P.T @ (q_['R'] - (q_['G'] - q0['G']) @ m), q_['rU']], vi(q_, Y)]); return z
        z = back(q, X); m[k] = v_[j].T @ (z[nd:] / s_[j]) / nc[k]; z = d * z[:nd]; true = float(np.sqrt(abs(z @ (A @ z)) / scale)); qm = s.rate(X, st, lambda q_, Y: (lambda z: np.r_[P @ (d * z[:nd])[:n], (d * z[:nd])[n:]])(back(q_, Y)), np.r_[np.sqrt(P.multiply(P) @ d[:n] ** -2.), 1 / d[n:]])
        ja = [b.S.jall(b.y + dt * X[o[i]:o[i + 1]]) for i, b in enumerate(B)]
        if not min(ja) > 0:
            for b, q_ in zip(B, sv): b.b, b.V, b.L, b.y, b.Q = q_
            raise Stop('inside out between points, least area ratio %.1e' % min(ja))
        bt, U = X[:o[-1]], X[o[-1]:]; s.last = (q, X, st); vis = fit = 0.
        if not s.vac: v = st['T'] @ X; f.lu.free(); u = f.back(v); uu = u.T.ravel(); kf = f.en(u); fit = s.Es - float(bb @ uu) + kf; vis = dt * s.mu * float(uu @ (f.V @ uu)); mom = s.rho * f.int @ u
        km = dis = stm = 0.
        for i, b in enumerate(B):
            S = b.S; bm, y1 = bt[o[i]:o[i + 1]], q['inf'][i][1]; Vh, om = U[3 * i:3 * i + 2], U[3 * i + 2]; V0, L0, b0 = b.V, b.L, b.b; b.V = V0 + (Vh - V0 + s.gm * b.dV) * (1 / (.5 + s.gm) if s.rg in (1, 3) else 1.); b.L = q['inf'][i][0]; ka = .5 * (1 / I[i] + 1 / b.I(y1)); b.b = b0 + (bm - b0 + s.gv * b.Q) / (.5 + s.gv) if s.two else bm.copy()
            dV, dL = b.V - V0, b.L - L0; dis += .5 * S.mass * float(dV @ dV) + .5 * dL ** 2 * ka if s.rg == 2 else 0.
            if s.rg == 3: a = dV - b.dV; dis += .5 * D16 * (S.mass * float(a @ a) + (dL - b.dL) ** 2 / b.Ir); b.dV, b.dL = dV, dL
            if s.rule == 3: c1 = S.change(b.y, y1) if S.ne else None; db = b.b - b0; a = db - b.Q; dis += .5 * D16 * S.s ** 2 * float(a @ (S.M @ a)) + (S.store([u_ - w_ for u_, w_ in zip(c1, b.P)]) if S.ne else 0.); b.P, b.Q = c1, db
            stm += b.store(s.rule, s.rg); b.y = y1; b.c = b.c + dt * Vh; b.th += dt * om; km += b.kin()
        Ee = sum(b.S.energy(b.y) for b in B); k1 = 0.
        for b in B:
            if s.two: b.twist(-dt * b.L / b.I())
            b.b, b.Q = (b.project(b.b), b.project(b.Q)) if b.S.s else (b.b, b.Q)
        k1 = sum(b.kin() for b in B); s.t += dt; ex = {}
        if not s.vac: ex = s.carry(f, u, v, U, c0, t0, st); ex.update(kf=kf, dtr=(s.rho * f.int @ ex.pop('ut') - mom).tolist())
        s.E = k1 + Ee + s.Es; s.St = sum(b.store(s.rule, s.rg) for b in B); lo, hi = min(a[0] for a in qb), max(a[1] for a in qb); ca = [2 * np.sqrt(3 * np.linalg.eigvalsh(ri.T @ (b.S.M1 @ ri))[0] / b.S.mass) / s.h for b in B for ri in [b.S.r(b.y)]]; say = ['q'] * int(qm >= 1) + ['thin'] * int(min(ca) < 1.999 and not s.vac) + ['residual'] * int(true > 100 * s.tol) + ['store'] * int(s.St < 0) + ['rise'] * int(s.E + s.St - E0 - St0 - W > 1e-10 * max(s.E0, scale)); r = dict(t=s.t, E=s.E, dE=s.E - E0 - W, St=s.St, dT=s.E + s.St - E0 - St0 - W, true=true, q=qm, qb=max(-lo, hi), qs=-lo, say=' '.join(say), jall=min(b.S.jall(b.y) for b in B), dis=dis, cells=ca, W=W, Ee=Ee, kin=k1, fit=fit, vis=vis, turn=k1 - km, it=it + 1, res=hist[-1], hist=[float('%.2e' % a) for a in hist], jmin=min(wall(0 * X)), U=U.tolist(), V=[b.V.tolist() for b in B], w=[b.L / b.I() for b in B], c=[b.c.tolist() for b in B], th=[b.th for b in B], area=[b.S.area(b.y) for b in B], L=[b.L for b in B], **ex); r['led'] = km + Ee + (0. if s.vac else kf) - sum(km0) - Ee0 - Es0 - W + fit + vis + dis + stm - St0; s.log.append(r); return r
    def rate(s, X, st, one, w):
        "largest size of an eigenvalue of one plain pass for small errors at X (Arnoldi, nk vectors; one(system, X) is the pass's change)"
        if not s.nk or not any(b.S.ne and b.S.s for b in s.B): return 0.
        nm = lambda a: float(np.sqrt((w * a) @ (w * a))); v = np.random.default_rng(0).standard_normal(len(X)) / w; size = max(nm(X), 1e-300); V = [v / nm(v)]; H = np.zeros((s.nk + 1, s.nk))
        for k in range(s.nk):
            e = 1e-6 * size; a = V[-1]; r = []
            for sg in (1, -1): Y = s.snap(X + sg * e * a, st['o']); r.append(Y - X + one(s.system(Y, st, False), Y))
            z = (r[0] - r[1]) / (2 * e)
            for _ in range(2):
                for i, b in enumerate(V): h = float(b @ (w * w * z)); H[i, k] += h; z = z - h * b
            H[k + 1, k] = nm(z)
            if H[k + 1, k] < 1e-10: break
            V.append(z / H[k + 1, k])
        return float(np.abs(np.linalg.eigvals(H[:k + 1, :k + 1])).max())
    def snap(s, X, o):
        "rates of exactly rigid parts put back to a shift and a turn with the present mean arms"
        X = X.copy()
        for i, b in enumerate(s.B):
            S = b.S
            if not S.parts: continue
            x = X[o[i]:o[i + 1]].reshape(-1, 2); rm = S.r(b.y + s.dt / 2 * x.ravel())
            for p, w in zip(S.parts, S.pw): a = rot(rm[p] - w @ rm / w.sum()); q = w[p] / w.sum(); m = q @ x[p]; x[p] = m + a * float(q @ (a * (x[p] - m)).sum(1)) / float(q @ (a ** 2).sum(1))
        return X
    def carry(s, f, u, v, U, c0, t0, st):
        "transport on the old region, then the old field moved with the faces onto the new region. The only part that knows how the fluid is carried"
        dt, B, m = s.dt, s.B, s.m; n = s.mesh(); ps = getattr(m, 'parts', [m]); k = np.r_[0, np.cumsum([len(b.S.fd) for b in B])]; vc, z = [], []
        for i, (p, b) in enumerate(zip(ps, B)):
            Vh, om, c = U[3 * i:3 * i + 2], U[3 * i + 2], c0[i]; Qi = Rm(dt * om); vc.append(p.carried(p.Z + v[k[i]:k[i + 1]].reshape(-1, 2), lambda x: x + Vh + om * rot(x - c), 1) - p.Y); z.append(geo.moved(p.P, p.K, p.BC, p.VI, p.Y, p.carried(b.x()[b.S.bnd], lambda x: b.c + (x - c) @ Qi.T, 1)))
        ut = f.transport(u, dt, np.concatenate(vc)); et = f.en(ut); Qo, J = np.concatenate([a[0] for a in z]), np.concatenate([a[1] for a in z]); jm = min(a[2] for a in z)
        if len(B) > 1: Qo, J = Qo[m.o], J[m.o]
        if not jm > 0: raise Stop('fold %.1e' % jm)
        L, E, Sm, ar, npoly = geo.overlay(m.P, m.S, m.cell, f.loc(ut), Qo, J, 1 / np.sqrt(J), n.P, n.S, n.cell, n.ptr, n.nx, n.ny, n.h, geo.LQ, geo.WQ); s.b = L * s.rho; s.Es = et; s.m = n
        return dict(ut=ut, tr=et - f.en(u), ca=.5 * s.rho * E - et, cover=float(ar - n.A.sum()), Jmap=[float(J.min()), float(J.max())], film=float(getattr(n, 'gap', 0.)), lerr=f.err, terr=f.terr)
