"""COPY of the frozen rig.py with free sizes a, b and a drift W of the frame (velocities kept relative to it; carrier and place use the sum); same rules, same numbers at W = 0.
Step rules in the 2-D cut-cell rig (cut2d.py, unchanged): transport kept among the fields that obey the rows.
R0  norm-keeping transport on the old space without rows, move, read, one backward Euler solve.
R1  the transport carries the last solve's change k.
TP  Cayley step of the transport inside the rows' space, one non-symmetric saddle solve; then move, read, solve as R0.
TKm the same inside a Krylov space of m fields, m-1 symmetric solves (mass with rows); norm kept for any m.
TPG TP closed by a Galerkin step in span{u, change}: norm kept whatever the solve's error. TPB, TPBG: change spoiled by 10 % (control).
UjG j passes of the present row-less transport solve and one symmetric projection, closed by the same Galerkin step.
suffix S (TPS, TK3S): polar step at a moving wall, two more symmetric solves.   suffix F: a held axis is left free in the transport.
python rig.py out.json rule=TK3 n=24 spt=60 turns=10 body=disc
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, sys, json, time
from cut2d import Rig, REG


class R(Rig):
    cost = None; Wd = np.zeros(2)
    def val(s, sp_, a): return Rig.val(s, sp_, a) + s.Wd
    def tally(s, lu, nrhs, kind):
        if s.cost is None: return
        L, U = lu.L, lu.U; l = np.diff(L.tocsc().indptr) - 1; u = np.diff(U.tocsr().indptr); s.cost.append((kind, int(L.nnz + U.nnz), float(2. * (l * u).sum()), nrhs))

    def saddle(s, S, M, hold):
        """factor of [M + REG, B'; B, -eps] on the live unknowns, held twist entries out; returns f(load) -> field in the rows' space"""
        i, sc = S['act'], S['sc']
        if hold: keep = ~np.isin(i, [s.nd - 3, s.nd - 2]); i, sc = i[keep], sc[keep]
        D = sp.diags(sc); A = D @ M[i][:, i] @ D + REG * sp.eye(len(i)); B = S['B'][:, i] @ D; m = B.shape[0]
        Z = sp.bmat([[A, B.T], [B, -1e-11 * sp.eye(m)]], format='csc'); lu = spl.splu(Z); cnt = [0]
        def f(load):
            r = np.r_[sc * load[i], np.zeros(m)]; x = lu.solve(r); x = x + lu.solve(r - Z @ x); y = np.zeros(s.nd); y[i] = sc * x[:len(i)]; cnt[0] += 1; return y
        f.lu, f.cnt = lu, cnt; return f

    def cayley(s, S, u, dt, hold):
        """exact in-row Cayley step (non-symmetric saddle): the change d obeys the rows, d = -dt P N (u + d / 2)"""
        N = s.skew(S, s.val(S, u)); f = s.saddle(S, S['M'] + dt / 2 * N, hold); d = f(-dt * (N @ u)); s.tally(f.lu, f.cnt[0], 'transport saddle, non-symmetric'); return u + d

    def close(s, S, u, d, dt):
        """Galerkin Cayley step in span{u, d}: keeps the norm whatever solver made d; returns u + d if d is exact"""
        N = s.skew(S, s.val(S, u)); M = S['M']; nu = np.sqrt(u @ M @ u); V = [u / nu]; w = d
        for _ in range(2): w = w - (V[0] @ (M @ w)) * V[0]
        r = np.sqrt(w @ M @ w)
        if r <= 1e-14 * nu: return u
        t = dt / 2 * float((w / r) @ (N @ V[0])); return nu * ((1 - t * t) * V[0] - 2 * t * w / r) / (1 + t * t)

    def passes(s, S, u, dt, hold, m):
        """m passes of (row-less transport solve, symmetric projection), towards the exact in-row Cayley change"""
        N = s.skew(S, s.val(S, u)); M = S['M']; Z = M + dt / 2 * N; f = s.saddle(S, M, hold); q = np.zeros(s.nd); g = (M - dt / 2 * N) @ u
        i, sc = S['act'], S['sc']; D = sp.diags(sc); A = (D @ Z[i][:, i] @ D + REG * sp.eye(len(i))).tocsc(); lu = spl.splu(A)
        for _ in range(m):
            r = sc * (g - M @ q)[i]; x = lu.solve(r); x = x + lu.solve(r - A @ x); w = np.zeros(s.nd); w[i] = sc * x; e = w - u; d = f(M @ e); q = q + e - d
        s.tally(lu, m, 'transport, no rows'); s.tally(f.lu, m, 'mass with rows, symmetric'); return d

    def krylov(s, S, u, dt, hold, m, f):
        N = s.skew(S, s.val(S, u)); M = S['M']; nu = np.sqrt(u @ M @ u); V = [u / nu]; s0 = None
        for j in range(m - 1):
            w = f(N @ V[-1]); s0 = s0 or np.sqrt(w @ M @ w)
            for _ in range(2):
                for v in V: w = w - (v @ (M @ w)) * v
            r = np.sqrt(w @ M @ w)
            if r <= 1e-12 * s0 or r == 0: break                      # the space is exhausted (rounding), nothing to add
            V.append(w / r)
        V = np.array(V).T; T = V.T @ (N @ V); T = (T - T.T) / 2; J = np.eye(len(T)); s.cn = max(getattr(s, 'cn', 0.), dt / 2 * np.linalg.norm(T, 2)); return V @ np.linalg.solve(J + dt / 2 * T, (J - dt / 2 * T)[:, 0]) * nu


def run(rule='TK3', n=24, spt=60, turns=10., body='ell', drift=0., mu=4.5e-4, rhob=10., log=0, out=None, steps=0, x0=.52, y0=.47, start=1, pin=0, fx=0., foff=-1, release=-1, cost=0, w0=1., a=0., b=0., V=-1., ang=.7, Wx=0., Wy=0., th0=.3):
    if not a: a, b = (.2, .12) if body == 'ell' else (.15, .15)
    s = R(n, a, b, mu=mu, rhob=rhob); dt = 2 * np.pi / spt; Ns = steps or int(round(turns * spt)); s.Wd = np.array([Wx, Wy]); drift = V / .15 if V >= 0 else drift; pose = np.array([x0, y0, th0]); nd = s.nd
    U0 = np.array([drift * .15 * np.cos(ang), drift * .15 * np.sin(ang), w0]); s.Vg = U0[:2].copy() if pin else None; old = s.build(pose, pose); M = old['M']
    a0 = np.zeros(nd); a0[-3:] = U0; u, _ = s.solve(dict(old, K=0 * old['K']), M @ a0, 1.); k = np.zeros(nd); E0 = .5 * u @ M @ u; t0 = time.time()
    polar = rule.endswith('S'); free = rule.endswith('F'); base = rule.rstrip('SF'); held = bool(pin) and not np.any(s.Vg) and not free
    if base == 'R1':
        for _ in range(start): Nk = s.skew(old, s.val(old, u)); ut = s.msolve(old, M + dt / 2 * Nk, (M - dt / 2 * Nk) @ u + M @ k); w = ut - k; k = s.solve(old, M @ w, dt)[0] - w
    rec = dict(U=[], E=[], W=[], born=[], pose=[], tr=[], rd=[], fl=[], visc=[], div=0., E0=float(E0))
    for it in range(Ns):
        if it == release: s.Vg = None; held = False
        f = np.zeros(nd); f[nd - 3] = fx if (foff < 0 or it < foff) else 0.; Mo = old['M']; e0 = .5 * u @ Mo @ u; s.cost = [] if cost and it == Ns - 1 else None
        pn = pose + dt * (u[-3:] + np.r_[s.Wd, 0.]); new = s.build(pn, pose); Mn = new['M']
        if base == 'R1':
            P = s.msolve(new, Mn, np.stack(s.read(new, old, [u, k]), 1)); up, kp = P.T; Nk = s.skew(new, s.val(new, up)); ut = s.msolve(new, Mn + dt / 2 * Nk, (Mn - dt / 2 * Nk) @ up + Mn @ kp); w = ut - kp; ew = .5 * ut @ Mn @ ut; load = Mn @ w; er = ew
        else:
            if base == 'R0':
                Nk = s.skew(old, s.val(old, u)); ut = s.msolve(old, Mo + dt / 2 * Nk, (Mo - dt / 2 * Nk) @ u)
                if s.cost is not None: i, sc = old['act'], old['sc']; D = sp.diags(sc); s.tally(spl.splu((D @ (Mo + dt / 2 * Nk)[i][:, i] @ D + REG * sp.eye(len(i))).tocsc()), 1, 'transport, no rows, non-symmetric')
            elif base[:2] == 'TP':
                ut = s.cayley(old, u, dt, held)
                if 'B' in base: ut = u + 1.1 * (ut - u)
                if 'G' in base: ut = s.close(old, u, ut - u, dt)
            elif base[0] == 'U': ut = s.close(old, u, s.passes(old, u, dt, held, int(base[1])), dt)
            else: fo = s.saddle(old, Mo, held); ut = s.krylov(old, u, dt, held, int(base[2:]), fo); s.tally(fo.lu, fo.cnt[0], 'transport, mass with rows, symmetric')
            ew = .5 * ut @ Mo @ ut; Eo, _, _ = s.ops(new['X'], new['ci'], new['cj'], pose, grad=False); W = new['W']
            hf = ut
            if polar:                                                # (3 u - C'C u) / 2 with C the projection old rows' space -> new
                fn = s.saddle(new, Mn, held); fo2 = s.saddle(old, Mo, held); c, = s.read(new, old, [ut]); c = fn(c)
                back = Eo[0].T @ (W * (new['E'][0] @ c)) + Eo[1].T @ (W * (new['E'][1] @ c)); back[-3:] += s.MX * c[-3:]; hf = 1.5 * ut - .5 * fo2(back)
                s.tally(fn.lu, 1, 'polar, symmetric'); s.tally(fo2.lu, 1, 'polar, symmetric')
            load, = s.read(new, old, [hf]); er = .5 * float(W @ ((Eo[0] @ ut) ** 2 + (Eo[1] @ ut) ** 2)) + .5 * float(s.MX @ ut[-3:] ** 2)     # the same field's energy on the new points
        u1, dv = s.solve(new, load + dt * f, dt); e1 = .5 * u1 @ Mn @ u1
        if s.cost is not None:
            i, sc = new['act'], new['sc']; D = sp.diags(sc); A = D @ (Mn / dt + new['K'])[i][:, i] @ D; ev = A.diagonal().mean(); B = new['B'][:, i] @ D; s.tally(spl.splu(sp.bmat([[A, B.T * ev], [B * ev, -1e-11 * ev * sp.eye(B.shape[0])]], format='csc')), 1, 'the solve, symmetric'); rec['cost'] = s.cost
        rec['born'].append(int(len(np.setdiff1d(new['act'], old['act'])) + len(np.setdiff1d(new['wetc'], old['wetc'])))); rec['tr'].append(float(ew - e0)); rec['rd'].append(float(er - ew)); rec['visc'].append(float(dt * u1 @ new['K'] @ u1))
        rec['W'].append(float(dt * s.power + dt * f @ u1)); rec['E'].append(float(e1)); rec['U'].append(u1[-3:].tolist()); rec['pose'].append(pn.tolist()); rec['div'] = max(rec['div'], dv)
        if base == 'R1': k = u1 - w
        u, pose, old = u1, pn, new
        if log and it % log == 0: print(it, np.round(pose, 4), np.round(u[-3:], 5), 'E/E0 %.6f' % (e1 / E0), 'born', rec['born'][-1], round(time.time() - t0, 1), flush=True)
        if not np.isfinite(e1) or min(pose[0], pose[1], 1 - pose[0], 1 - pose[1]) < max(a, b) + .02: rec['stopped'] = it; break
    rec.update(a=a, b=b, V=float(np.hypot(*U0[:2])), ang=ang, Wx=Wx, Wy=Wy, x0=x0, y0=y0, rule=rule, n=n, spt=spt, pin=pin, body=body, drift=drift, mu=mu, rhob=rhob, cn=float(getattr(s, 'cn', 0.)), fx=fx, foff=foff, release=release, seconds=round(time.time() - t0, 1))
    if out: json.dump(rec, open(out, 'w'))
    return rec


def summ(r):
    """one line of readings: rises are judged on the total less the work done"""
    E = np.array(r['E']); E0 = r['E0']; Ep = np.r_[E0, E]; W = np.array(r['W']); d = np.diff(Ep) - W; rd = np.array(r['rd']); w = np.array(r['U'])[:, 2]; d2 = np.sort(np.abs(np.diff(w, 2)) * r['spt'])
    return dict(spin=w[-1], E=E[-1] / E0, up=int((d > 1e-11 * E0).sum()), big=float(d.max() / E0), up_x=int((d - rd > 1e-11 * E0).sum()), big_x=float((d - rd).max() / E0), upv=int((d - rd + np.array(r['visc']) > 1e-11 * E0).sum()), steps=len(E), tr=float(np.sum(r['tr']) / E0), rd=float(rd.max() / E0), visc=float(np.sum(r['visc']) / E0), births=int(np.sum(r['born'])), kick=float(d2[-1]), kick5=float(d2[-5]) if len(d2) > 5 else 0.)


if __name__ == '__main__':
    import gzip; out = []
    for z in ' '.join(sys.argv[2:]).split(','):
        kw = {}
        for q in z.split(): k, v = q.split('='); kw[k] = v if k in ('rule', 'body') else (int(v) if k in ('n', 'spt', 'log', 'steps', 'start', 'pin', 'foff', 'release', 'cost') else float(v))
        r = run(**kw); q = summ(r); r['s'] = q; out.append(r); print(z, {k: (v if isinstance(v, int) else float('%.6g' % v)) for k, v in q.items()}, r['seconds'], 's', r.get('stopped', ''), flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
