"""jm.py: one step of multi.march2 taken apart, so that the same step can be solved with other sets of functions at the same place.
prep: every matrix of the step (no set in it). fin: the two solves for given sets. ridge > 0: nobody is left out, every function carries ridge x (its mass alone) as a mass of its own."""
import sys, json, os, time, resource, numpy as np, scipy.sparse as sp, multi as m, sc
from multi import EPS, lin
dot = lambda M, a: a @ (M @ a) / 2
class Go:
    def __init__(s, form, dt, pose, rate, ridge=0., nuf=None):
        s.s, s.dt, s.pose, s.rate, s.ridge = form, dt, pose, rate, ridge; f = form; s.o = f.told; s.may = np.setdiff1d(np.flatnonzero(f.may), f.told); s.alone = np.maximum(f.rho, 1e-300) * f.alone; d = ridge * s.alone; d[~f.may] = 0; d[f.told] = 0; s.D = sp.diags(d); s.nuf = nuf
        c = np.array(pose(0.), float); M0 = f.assemble(c, False)[0]; s.act = s.set(np.diag(M0)); x = np.zeros(f.N); x[s.o] = np.array(rate(0.), float).ravel(); M0 = sp.csr_matrix(M0) + s.D
        if abs(x).max() > 0: x = lin(M0, 0 * x, s.act, x)[0]
        s.st = dict(x=x, xo=x, c=c, act=s.act, M0=M0, q=x[s.o], n=0, x0=0.)
    def set(s, d, tau=None):
        if s.ridge: return s.may
        return s.may[d[s.may] > (tau or s.s.tau) * s.alone[s.may]]
    def prep(s, st, way=None):                  # way: extra move of the places, smooth in the step, ends with speed nought; the old flow and place stay
        f, dt = s.s, s.dt; n = st['n'] + 1; t = n * dt; w = np.zeros((f.nbod, 3)) if way is None else np.asarray(way, float); z = lambda u: u * u * (3 - 2 * u); z1 = lambda u: 6 * u * (1 - u) / dt
        c1 = np.array(s.pose(t), float) + w; M1, K1 = f.assemble(c1); d = np.diag(M1).copy(); M1, K1 = sp.csr_matrix(M1) + s.D, sp.csr_matrix(K1); K1 = K1 * (s.nuf(w) if s.nuf else 1.); npt = sum(f.npt); A = [[st['M0'] / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):
            cu = np.array(s.pose(t - dt + u * dt), float) + z(u) * w; vu = np.array(s.rate(t - dt + u * dt), float) + z1(u) * w; px, pw = f.points(cu); Mq, N = f.carry(f.rows(cu + 1j * EPS * vu, px, pw), vu, st['x'] + u * (st['x'] - st['xo'])); S = sp.csr_matrix(dt / 2 * ((N - N.T) / 2)); Mq = sp.csr_matrix(Mq) + s.D; p = (1 - u, u); del N
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        return dict(A=sp.bmat(A, format='csr'), M1=M1, K1=K1, d=d, c1=c1, t=t, n=n, q1=np.array(s.rate(t), float).ravel(), npt=npt)
    def fin(s, st, P, new=None, act=None):
        N, dt, o = s.s.N, s.dt, s.o; M0, M1, K1, x = st['M0'], P['M1'], P['K1'], st['x']; new = s.set(P['d']) if new is None else new; act = st['act'] if act is None else act; f = np.union1d(act, new); fa = f[M0.diagonal()[f] > 0]
        y = np.zeros(2 * N); y[o] = y[N + o] = st['q']; y, R = lin(P['A'], np.r_[M0 @ x, np.zeros(N)], np.r_[fa, f + N], y, False); a, b = y[:N], y[N:]; Ra, Rb = R[o], R[N + o]; W1 = Ra @ a[o] + Rb @ b[o]
        y = np.zeros(N); y[o] = P['q1']; x1, R2 = lin(M1 + dt * K1, M1 @ b, new, y); R2 = R2[o]; Di = dt * (x1 @ (K1 @ x1)); E0, E1 = dot(M0, x), dot(M1, x1); W = W1 + R2 @ x1[o]
        r = dict(F=((Ra + Rb + R2) / dt), F1=(Ra + Rb) / dt, E=E1, false=E1 - E0 + Di - W, W=W, l1=dot(M0, a - x), l2=dot(M1, x1 - b), n=len(new)); return r, dict(x=x1, xo=x, c=P['c1'], act=new, M0=M1, q=P['q1'], n=P['n'])
    def run(s, T, say=None):
        out = []
        while s.st['n'] < round(T / s.dt): P = s.prep(s.st); r, new = s.fin(s.st, P); r['t'] = P['t']; out.append(r); say and say(r, P); s.st = new
        return out
def size(F, hold): F = np.asarray(F).reshape(-1, 3); return np.hypot(F[:, 0], F[:, 1]) / hold     # a body's force error, share of its holding force
def who(f, i):                                  # which function: ('b', body, along, around) or ('r', ix, iy)
    if i >= f.r0: a, b = divmod(int(i - f.r0), f.Y.n); return ['r', a, b]
    k = int(np.searchsorted(f.o, i, 'right') - 1); q = int(i - f.o[k]) - 4; return ['b%d' % k, *divmod(q, f.B[k].T.n)] if q >= 0 else ['c%d' % k, q, 0]
def gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
