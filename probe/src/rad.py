"""rad.py: the cube's march with friction INSIDE the carrying solve (one unsymmetric solve of twice the size, nothing after it). A test. Same grids, sums, weak law and helper as c3d.py"""
import numpy as np, json, sys, time, numba as nb
from c3d import *
import c3d
@nb.njit(parallel=True, cache=True)
def applyK(ip, ix, KA, KB, a, b, dt, q, nt):
    """friction's part of the rows: dt/2 sum over the two times of (weight of the time) x K x(s)"""
    n = len(a); ya = np.zeros((nt, n)); yb = np.zeros((nt, n)); q0, q1 = q, 1 - q; xa = (1 - q0)*a + q0*b; xb = (1 - q1)*a + q1*b; cu = np.searchsorted(ip, np.linspace(0, ip[n], nt + 1).astype(np.int64)); cu[0] = 0; cu[nt] = n
    for t in nb.prange(nt):
        A, B = ya[t], yb[t]
        for I in range(cu[t], cu[t + 1]):
            for p in range(ip[I], ip[I + 1]):
                J = ix[p]; ka, kb = .5*dt*KA[p], .5*dt*KB[p]
                A[I] += (1 - q0)*ka*xa[J] + (1 - q1)*kb*xb[J]; B[I] += q0*ka*xa[J] + q1*kb*xb[J]
                if J != I: A[J] += (1 - q0)*ka*xa[I] + (1 - q1)*kb*xb[I]; B[J] += q0*ka*xa[I] + q1*kb*xb[I]
    for t in range(1, nt): ya[0] += ya[t]; yb[0] += yb[t]
    return ya[0], yb[0]
class Sym:
    """the cheap helper: carrying left out, l = 2 + i sqrt 2 by its size 2.449, so ONE symmetric positive matrix, mass + .408 step x friction, serves both parts of both stages (recipe of a sister program)"""
    def __init__(s, pat, MA, MB, SA, SB, dt, N, d, double=True, K=None):
        B = np.array([[3, 1.], [-3, 1]]); ev, W = np.linalg.eig(B); k = np.argmax(ev.imag); s.w = W[:, k]; s.u = np.linalg.inv(W)[k] @ np.array([[4., -2], [-2, 4]]); s.N = N; s.F = Chol(pat, 6**.5*.5*(MA + MB) + dt*.5*(K[0] + K[1]), N)
    def solve(s, r): N = s.N; y = s.u[0]*r[:N] + s.u[1]*r[N:]; y = s.F.solve(y.real) + 1j*s.F.solve(y.imag); return np.concatenate([2*(s.w[0]*y).real, 2*(s.w[1]*y).real])
    def free(s): s.F.free()
def march(o, out=None):
    t0 = time.time(); s = setup(o); dt = o['dt']; ns = o['steps']; ax = o.get('ax', 0); sg = o.get('sg', 1.); cen0 = np.array(o['cen'], float); eps = o.get('eps', 1e-9); nu = o.get('nu', 1.); e = np.zeros(3); e[ax] = sg; n, N = s.n, s.N; qs = .5 - 12**-.5; tol = o.get('tol', 1e-9); R0 = rot(1, o.get('tilt', 0.)); P = lambda w: cen0 + e*float(w); rows = []; say = lambda d: print(json.dumps(d, default=float), flush=True); eb = R0.T @ e; f = s.fac
    g0 = s.pieces(P(0), R0); pat = s.pattern([g0]); M0, K0 = s.sums(g0, pat, (1, 1, 0)); wM, wK = hold(s, g0, pat, M0, K0, eps); K0 = None; M0[pat[0][:-1]] += wM; x0 = np.zeros(n); xa = None; k0 = 0
    say(dict(rad=1, unknowns=N, points=g0['points'], nnz=len(pat[1]), sec=round(time.time() - t0, 1), gib=mem()))
    if o.get('resume'): z = np.load(o['resume']); k0 = int(z['k']); x0, xa = z['x0'].astype(float), z['xa'].astype(float); rows = json.loads(str(z['rows'])); g0 = s.pieces(P(way(k0*dt)), R0); pat = s.pattern([g0]); M0 = s.sums(g0, pat, (1, 0, 0))[0]; M0[pat[0][:-1]] += wM
    for k in range(k0, ns):
        t1 = time.time(); t = k*dt; w0, w1 = float(way(t)), float(way(t + dt)); vb = float(ramp(t + dt)); va = 2*(w1 - w0)/dt - vb; Va, Vb = np.zeros(6), np.zeros(6); Va[:3] = eb*va; Vb[:3] = eb*vb; qq = (qs, 1 - qs); sp_ = [va + q*(vb - va) for q in qq]
        g1 = s.pieces(P(w1), R0); gq = [s.pieces(P(w0 + dt*(q*va + q*q*(vb - va)/2)), R0, o.get('rq', -2)) for q in qq]; pat1 = s.pattern([g0, g1] + gq); g0 = None; dg = pat1[0][:-1]; u = time.time(); M1 = s.sums(g1, pat1, (1, 0, 0))[0]; M1[dg] += wM; m0 = np.zeros(len(pat1[1])); remap(*pat, M0, *pat1, m0); M0 = m0; m0 = pat = None; ts = time.time() - u; npts = g1['points']
        y0, y1 = x0, (x0 if xa is None else 2*x0 - xa); Mq, Kq = [None]*2, [None]*2; sol = np.concatenate([y0[:N], y1[:N]]); M0x = symv(*pat1, M0, x0, NP); told6 = np.zeros(n), np.zeros(n); told6[0][N:] = Va; told6[1][N:] = Vb; its, true, alarm, tf, tg = [], [], None, 0., 0.
        for ps in range(o.get('passes', 2)):
            u = time.time(); Sq = []
            for i, q in enumerate(qq):
                c = y0 + q*(y1 - y0); c[N:] = 0; c[N:N + 3] = eb*sp_[i]; w = s.sums(gq[i], pat1, (ps == 0, ps == 0, 1), e*sp_[i], None, c); npts += gq[i]['points']
                if ps == 0: w[0][dg] += wM; w[1] *= nu; w[1][dg] += wK; Mq[i], Kq[i] = w[0], w[1]
                Sq.append(w[-1])
            ts += time.time() - u
            def A(a, b): r = apply6(*pat1, M0, M1, *Mq, *Sq, a, b, dt, qs, NP); v = applyK(*pat1, *Kq, a, b, dt, qs, NP); return r[0] + v[0], r[1] + v[1]
            pad = lambda z: (np.append(z[:N], np.zeros(6)), np.append(z[N:], np.zeros(6))); fr = lambda r: np.concatenate([r[0][:N], r[1][:N]]); rh = np.concatenate([M0x[:N], np.zeros(N)]) - fr(A(*told6)); Az = lambda z: fr(A(*pad(z)))
            dd = 1/np.sqrt(np.concatenate([M0[dg][:N], M1[dg][:N]])); u = time.time(); Bk = (Sym if o.get('sym') else Mean)(pat1, *Mq, *Sq, dt, N, 1/np.sqrt(.5*(M0[dg] + M1[dg])[:N]), True, Kq); tf += time.time() - u; u = time.time()
            sol, it, res = gmres(Az, Bk.solve, dd, rh, sol, tol, cap=o.get('cap', 400)); Bk.free(); Bk = None; its.append(it); true.append(res[-1]); a, b = pad(sol); a[N:] = Va; b[N:] = Vb; ra, rb = A(a, b); ra = ra - M0x; tg += time.time() - u
            if ps: d = y1 - b; d[N:] = 0; alarm = float(np.sqrt(symv(*pat1, M1, d, NP) @ d/(symv(*pat1, M1, b, NP) @ b)))
            y0, y1 = a, b
        en = lambda M, v: .5*v @ symv(*pat1, M, v, NP); E0, E1 = en(M0, x0), en(M1, b); st = en(M0, a - x0); xq = [a + q*(b - a) for q in qq]; loss = dt*sum(en(K, x) for K, x in zip(Kq, xq)); r1, r2 = ra[N:], rb[N:]; work = r1 @ Va + r2 @ Vb; wr = lambda v: np.concatenate([R0 @ v[:3], R0 @ v[3:]])
        row = dict(t=t + dt, F=(f*wr(r1 + r2)/dt).tolist(), F_end=(f*wr(4*r2 - 2*r1)/dt).tolist(), E=f*E1, loss=f*loss/dt, work=f*work, step_loss=f*st, shut=(E1 - E0 + loss + st - work)/max(E1, abs(work)), rise=(E1 - E0 + loss - work)/max(E1, abs(work)), its=its, true=true, alarm=alarm, points=npts, nnz=len(pat1[1]), t_sum=round(ts, 1), t_fac=round(tf, 1), t_it=round(tg, 1), sec=round(time.time() - t1, 1), gib=mem()); rows.append(row); say(row); assert np.isfinite(E1)
        xa, x0, M0, pat, g0 = a, b, M1, pat1, g1; Mq = Kq = Sq = gq = M1 = A = Az = None
        if out: np.savez_compressed(out + '.npz', k=k + 1, x0=x0, xa=xa, rows=json.dumps(rows)); json.dump(dict(o, unknowns=N, rows=rows), open(out + '.json', 'w'))
        if o.get('minutes') and time.time() - t0 > 60*o['minutes'] - 1.3*row['sec']: say(dict(stopped=k + 1)); break
    return rows
if __name__ == '__main__':
    for a in sys.argv[1:]: o = json.loads(a); march(o, o.pop('out', None))
