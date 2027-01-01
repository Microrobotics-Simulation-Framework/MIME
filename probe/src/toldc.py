"""toldc.py: R10MET's told.py (rule end) with the carrying flow of stage 1 chosen: con=raw (the last two flows drawn on, bodies' speeds as drawn on), old (bodies' own speeds replaced by the true ones at that time), tie (and each body's constant follows the change), two (the constant keeps its distance from that of least friction, K at stage 1's own places). From its page: told ways, today's step, but the friction of the solve read at several places along the way with each body's constant free to drift. Is the push over the whole step right then?
rule: end (today's), radz, trz, rad (no drift), gNz (N Gauss places). Writes out/NAME.json: t, F (force left on the bodies over the step), false, book, D"""
import sys, os, json, numpy as np, scipy.sparse as sp, multi as m, go, meet as k
EPS = m.EPS
def places(r):
    if r in k.WAY: return k.WAY[r]
    u, w = k.GL(int(r[1:].rstrip('zg'))); return list(u), list(w)
def conv(s, how, y, v, K):
    if how == 'raw': return y
    T = s.told; Z = s.o[:-1] + 3; e = v.ravel() - y[T]; y = y.copy(); y[T] += e
    if how == 'tie': y[Z] -= np.linalg.solve(K[np.ix_(Z, Z)], K[np.ix_(Z, T)] @ e)
    return y
def two(s, x, xo, v, vu, c0, cu):
    """each body's constant keeps its distance from that of least friction: read for x at its own place c0, set at this grid's place cu"""
    Z = s.o[:-1] + 3; G = lambda K, y: np.linalg.solve(K[np.ix_(Z, Z)], K[Z] @ y); y = x + v * (x - xo); y[s.told] = vu.ravel(); y[Z] += G(s.assemble(c0)[1], x) - G(s.assemble(cu)[1], y); return y
def march(s, dt, T, pose, rate, rule='end', say=None, how='raw'):
    c = np.array(pose(0.), float); x = np.zeros(s.N); q = np.array(rate(0.), float); t_ = s.told; M0 = s.assemble(c, False)[0]; act = s.on(M0); M0 = sp.csr_matrix(M0); xo = x; dot = lambda M, a: a @ (M @ a) / 2; u, w = places(rule); Z = s.o[:-1] + 3; nz = s.nbod if rule[-1] == 'z' else 0; out = []
    for n in range(1, round(T / dt) + 1):
        t = n * dt; at = lambda v: np.array(pose(t - dt + v * dt), float); c1 = at(1.); M1, K1 = s.assemble(c1); new = s.on(M1); M1 = sp.csr_matrix(M1); both = np.union1d(act, new); A = [[M0 / 2, 0], [0, M1 / 2]]
        for v in (.5 - 12**-.5, .5 + 12**-.5):
            cu, vu = at(v), np.array(rate(t - dt + v * dt), float); px, pw = s.points(cu); Mq, N = s.carry(s.rows(cu + 1j * EPS * vu, px, pw), vu, two(s, x, xo, v, vu, at(0.), cu) if how == 'two' else conv(s, how, x + v * (x - xo), vu, K1)); S = sp.csr_matrix(dt / 4 * (N - N.T)); Mq = sp.csr_matrix(Mq); p = (1 - v, v)
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        y = np.zeros(2 * s.N); f = np.setdiff1d(both, t_); fa = f[M0.diagonal()[f] > 0]; y[t_], y[s.N + t_] = q.ravel(), q.ravel(); y, R = m.lin(sp.bmat(A, format='csr'), np.r_[M0 @ x, np.zeros(s.N)], np.r_[fa, f + s.N], y, False); a, b = y[:s.N], y[s.N:]; Ra, Rb = R[t_], R[s.N + t_]; q1 = np.array(rate(t), float)
        KS = [(v, e, K1 if v == 1 else s.assemble(at(v))[1]) for v, e in zip(u, w)]; KS = [(v, e, k.kept(K, K1, Z) if v != 1 and rule[-1] == 'g' else K) for v, e, K in KS]; r = np.r_[M1 @ b, np.zeros(nz)]; B = M1 + dt * sp.csr_matrix(sum(e * K for _, e, K in KS)); f = np.setdiff1d(new, t_); f = f[B.diagonal()[f] > 0]
        if nz: C = sp.csr_matrix(dt * sum(e * (1 - v) * K[:, Z] for v, e, K in KS)); Q = dt * sum(e * (1 - v)**2 * K[np.ix_(Z, Z)] for v, e, K in KS); f = np.r_[f, s.N + np.arange(nz) if Q[0, 0] > 0 else []].astype(int); B = sp.bmat([[B, C], [C.T, sp.csr_matrix(Q)]], format='csr')
        y = np.zeros(s.N + nz); y[t_] = q1.ravel(); y, R2 = m.lin(B, r, f, y); x1 = y[:s.N]; R2 = R2[t_]; E0, E1 = dot(M0, x), dot(M1, x1); D = y @ (B @ y) - 2 * E1; W = Ra @ a[t_] + Rb @ b[t_] + R2 @ q1.ravel(); G = x1 @ (K1 @ x1) * dt; Fe = (Ra + Rb + (M1 @ (x1 - b))[t_]) / dt + K1[t_] @ x1
        out.append(dict(t=t, F=((Ra + Rb + R2) / dt).reshape(-1, 3).tolist(), Fend=Fe.reshape(-1, 3).tolist(), E=E1, W=W, D=D, Dend=G, false=E1 - E0 + D - W, book=E1 - E0 + D - W + dot(M0, a - x) + dot(M1, x1 - b), Ex=E0, Ea=dot(M0, a), Eb=dot(M1, b)))
        if say: say(out[-1])
        xo, x, act, M0, q = x, x1, new, M1, q1
    return out
if __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[2:]); rules = o.pop('con', 'raw,old,tie').split(','); dts = [float(v) for v in o.pop('dt', '.05').split(',')]; os.makedirs('out', exist_ok=True); tag = '-'.join([sys.argv[1]] + [a + b for a, b in o.items()]); s, pose, rate, T = go.scene(sys.argv[1], dict(o))
    for r in rules:
        for dt in dts:
            O = march(s, dt, T, pose, rate, 'end', how=r); W = np.mean([abs(v['W']) for v in O]); json.dump(O, open('out/%s-%s-dt%g.json' % (tag, r, dt), 'w')); print(tag, r, dt, 'false %.1e book %.0e of a mean step\'s work' % (max(v['false'] for v in O) / W, max(abs(v['book']) for v in O) / W), 'friction over that at the end %.3f to %.3f' % (min(v['D'] / v['Dend'] for v in O), max(v['D'] / v['Dend'] for v in O)), 'largest F', np.abs([v['F'] for v in O]).max(0).round(2).tolist(), flush=True)
