"""flow.py key=value: free discs in a room, end places as unknowns of the step, own step on the matrices of multi.py. One run of the step at trial places c1: the old flow is carried on grids going c0 -> c1,
then [M1 + dt K] x1 = M1 b + dt f is solved with the bodies' speeds FREE; miss = c1 - c0 - dt q(c1). The places are corrected from the misses (Broyden from slope 1), no differences.
rule: end (friction at c1), half (half at c0, half at c1, constants tied), noT, start"""
import sys, time, numpy as np, scipy.sparse as sp, multi as m
EPS = m.EPS
class NoAnswer(Exception): pass
def gaps(s, C):
    g = [np.hypot(*(C[i, :2]-C[j, :2]))-s.B[i].R-s.B[j].R for i in range(s.nbod) for j in range(i)]
    return np.array(g+[w.n@C[i, :2]-w.e-s.B[i].R for i in range(s.nbod) for w in s.W])
def bend(s, c0, c1):
    o = []
    for i in range(s.nbod):
        for j in range(i):
            r0, r1 = c0[i, :2]-c0[j, :2], c1[i, :2]-c1[j, :2]; o.append(((r1-r0)@(r1-r0))/(np.hypot(*r0)+np.hypot(*r1)))
    return np.array(o+[0.]*(4*s.nbod))
def tie(K0, K1, Z):
    g = lambda K: np.linalg.solve(K[np.ix_(Z, Z)], K[Z]); d = g(K0)-g(K1); N = len(K0); L = K0[:, Z]@d
    return K0-L-L.T+d.T@K0[np.ix_(Z, Z)]@d
def run(s, st, c1, dt, f, rule, told=None):
    """told: None, or (speeds held in the second solve) for body 0; the first solve holds its speeds at the step's start"""
    c0, x0, M0, act = st['c'], st['x'], st['M'], st['act']; w = (c1-c0)/dt; M1, K1 = s.assemble(c1); new = s.on(M1); both = np.union1d(act, new); M1s = sp.csr_matrix(M1); N_ = s.N
    A = [[M0/2, 0], [0, M1s/2]]
    for u in (.5-12**-.5, .5+12**-.5):
        cu = c0+u*(c1-c0); px, pw = s.points(cu); con = x0+u*(x0-st['xo']); con[s.told] = w.ravel(); Mq, N = s.carry(s.rows(cu+1j*EPS*w, px, pw), w, con); S = sp.csr_matrix(dt/4*(N-N.T)); Mq = sp.csr_matrix(Mq); p = (1-u, u)
        for i in (0, 1):
            for j in (0, 1): A[i][j] = A[i][j]+p[i]*p[j]*S+(j-i)*Mq/4
    fa = both[M0.diagonal()[both] > 0]; y = np.zeros(2*N_); h = s.told[:3] if told is not None else s.told[:0]; y[h] = y[N_+h] = x0[h]; y, R1 = m.lin(sp.bmat(A, format='csr'), np.r_[M0@x0, np.zeros(N_)], np.setdiff1d(np.r_[fa, both+N_], np.r_[h, h+N_]), y, False); b = y[N_:]; W1 = (R1[h]+0*h)@y[h]+R1[N_+h]@y[N_+h]
    K0 = st['K']; Z = s.o[:-1]+3; K = {'end': lambda: K1, 'half': lambda: (K1+tie(K0, K1, Z))/2, 'noT': lambda: (K1+K0)/2, 'start': lambda: K0}[rule](); Ks = sp.csr_matrix(K)
    r = M1s@b; r[s.told] += dt*f; y1 = np.zeros(N_)
    if told is not None: y1[h] = told
    x1, R2 = m.lin(M1s+dt*Ks, r, np.setdiff1d(new, h), y1); dot = lambda M, a: a@(M@a)/2; D = dt*(x1@(Ks@x1)); E0, E1 = dot(M0, x0), dot(M1s, x1)
    W = dt*f@x1[s.told]+W1+R2[h]@x1[h]; return dict(c=c1, x=x1, xo=x0, M=M1s, K=K1, act=new, E=E1, D=D, W=W, book=E1-E0+D-W+dot(M0, y[:N_]-x0)+dot(M1s, x1-b), up=E1-E0-W)
def step(s, st, dt, f, rule, most=25, say=None, told=None, place=None):
    c0 = st['c']; g0 = gaps(s, c0); q = st['x'][s.told].copy(); k = 1.
    if told is not None: q[:3] = (place-c0[0])/dt; q[3:] = q[3:] if gaps(s, c0+dt*q.reshape(-1, 3)).min() > 0 else q[:3]
    d = dt*q.reshape(-1, 3)
    base = c0 if told is None else c0+np.tile(d[0], (s.nbod, 1)); d = d-(base-c0)       # the told body is put on its place whole; only the free one's own way is cut
    while (gaps(s, base+k*d) < .3*g0).any(): k *= .7
    c = base+k*d; assert told is None or abs(c[0]-place).max() < 1e-12; J = np.eye(c.size); way = max(abs(dt*q).max(), 1e-3*dt); old = None
    for it in range(most):
        o = run(s, st, c, dt, f, rule, told); r = (c-c0).ravel()-dt*o['x'][s.told]
        if told is not None: r[:3] = 0
        if old is not None: dc = (c-old[0]).ravel(); J = J+np.outer(r-old[1]-J@dc, dc)/(dc@dc)
        d = -np.linalg.solve(J, r).reshape(-1, 3); g = gaps(s, c); k = 1.
        while (gaps(s, c+k*d) < .1*g).any(): k *= .7
        dg = (abs(gaps(s, c+k*d)-g)/g).max()
        if say: say('    run %d gap %.4e next %.1e of gap %.1e cut %.2g'%(it+1, g.min(), abs(d).max(), dg, k))
        if abs(d).max() < 1e-7*way and dg < 1e-6: o['runs'] = it+1; return o
        old = (c, r); c = c+k*d
    raise NoAnswer('gap %.2e next %.1e'%(g.min(), abs(d).max()/way))
def begin(s, c, V):
    x = np.zeros(s.N); x[s.told] = np.ravel(V); M, K = s.assemble(c); act = s.on(M); x = m.lin(M, 0*x, np.setdiff1d(act, s.told), x)[0]; M = sp.csr_matrix(M); return dict(c=c, x=x, xo=x, M=M, K=K, act=act, E=x@(M@x)/2)
def scene(name, H, rho, gap):
    R = dict(settle=(.8,), roll=(.8,), obl=(.8, .8), turn=(.8, .8))[name]; s = m.Many((8, 6), H, [m.Disc(r, 3*H, 2*H, H, h0=.015, lev=H/.25) for r in R], rho=rho, rb=rho); F = rho*.8
    if name == 'settle': return s, np.array([[3.1, .8+gap, 0]]), np.array([[1., 0, 0]]), np.array([F/4, -F, 0])
    if name == 'roll': return s, np.array([[3.1, .8+gap, 0]]), np.array([[1., 0, 0]]), np.array([F/4, -F/4, 0])
    if name == 'obl': h = .8; c = np.array([[2.6, 2.6, 0], [2.6+np.sqrt((1.6+gap)**2-h*h), 2.6+h, 0]]); return s, c, np.array([[1., 0, 0], [-1, 0, 0]]), np.zeros(6)
    d = 1.6+gap; u = np.array([np.cos(.7), np.sin(.7)]); w = 1/d; c = np.array([4.1, 3.05])+np.array([u, -u])*d/2; r = c-np.array([4.1, 3.05]); return s, np.c_[c, [0., 0.]], np.c_[-w*r[:, 1], w*r[:, 0], [w, w]], np.zeros(6)
sm = lambda z: np.clip(z, 0, 1)**2*(3-2*np.clip(z, 0, 1)); Vt = lambda t: sm(t/.25)-sm((t-.5)/.25)
def Xt(t):
    gx, gw = np.polynomial.legendre.leggauss(8); b = [0, .25, .5, .75, 9.]; return sum((min(t, b[i+1])-b[i])/2*(gw*Vt(b[i]+(min(t, b[i+1])-b[i])*(gx+1)/2)).sum() for i in range(4) if t > b[i])
def pushed(o):
    """body 0 told: speeds up to 1 over .25, slows to rest from t = .5 over .25; body 1 free, in front of it, pressed on it"""
    H, rho, dt, held = float(o.get('H', .5)), float(o.get('rho', 100)), float(o.get('dt', .05)), o.get('held', 'way'); s = m.Many((8, 6), H, [m.Disc(.8, 3*H, 2*H, H, h0=.015, lev=H/.25) for _ in (0, 1)], rho=rho, rb=rho)
    c = np.array([[2.9, 3, 0], [2.9+1.6+.01, 3, 0]]); st = begin(s, c, np.zeros((2, 3))); f = np.array([0, 0, 0, -rho*.4, 0, 0]); out = []; runs = []; bk = 0; stop = 'done'
    for k in range(round(.9/dt)):
        t0, t1 = k*dt, (k+1)*dt; P = np.array([2.9+Xt(t1), 3, 0]); v = np.array([Vt(t1) if held == 'end' else (Xt(t1)-Xt(t0))/dt, 0, 0]); 
        try: st = step(s, st, dt, f, o.get('rule', 'half'), told=v, place=P)
        except (NoAnswer, ValueError, np.linalg.LinAlgError) as e: stop = 'NO ANSWER at t %.4f (gap before %.2e): %s'%(t1, gaps(s, st['c'])[0], str(e)[:60]); break
        out.append('%.3g:%.2e'%(t1, gaps(s, st['c'])[0])); runs.append(st['runs']); bk = max(bk, abs(st['book'])/max(st['E'], 1e-9))
    print('PUSH '+' '.join(sys.argv[1:]), '|', stop, 'runs mean %.1f most %d book %.0e'%(np.mean(runs or [0]), max(runs or [0]), bk), 'gaps', ' '.join(out[::max(1, round(.05/dt))]), flush=True)
if __name__ == '__main__' and 'scene=push' in sys.argv: pushed(dict(v.split('=') for v in sys.argv[1:]))
elif __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[1:]); H, rho, dt, T, rule = float(o.get('H', .5)), float(o.get('rho', 100)), float(o.get('dt', .05)), float(o.get('T', .6)), o.get('rule', 'half'); first = int(o.get('first', 0)); s, c, V, f = scene(o['scene'], H, rho, float(o.get('gap', .3))); st = begin(s, c, V); E0 = st['E']; p = lambda *a: print(*a, flush=True)
    todo = [(dt, 0)]*round(T/dt); t = 0.; runs = []; halved = 0; up = -1e99; book = 0; low = 1e9; ratio = 0; W = 0; k = 0; stop = ''; t0 = time.time()
    while todo:
        h, lev = todo.pop()
        try:
            o1 = step(s, st, h, f, rule, say=p if int(o.get('v', 0)) > 1 else None); a = (bend(s, st['c'], o1['c'])/gaps(s, st['c'])).max()
            if first and a > 1: raise NoAnswer('bend over gap %.2f'%a)
        except NoAnswer as e:
            p('  HALVED t %.5f step %.5g gap %.2e: %s'%(t, h, gaps(s, st['c']).min(), e)); halved += 1
            if lev >= 4: stop = 'STOP at t %.4f'%t; break
            todo += [(h/2, lev+1)]*2; continue
        st = o1; t += h; runs.append(o1['runs']); up = max(up, o1['up']/E0); book = max(book, abs(o1['book'])/E0); low = min(low, gaps(s, st['c']).min()); ratio = max(ratio, a); W += o1['W']
        if int(o.get('v', 0)): p('t %.5f gap %.4e E %.5g bend/gap %.2g runs %d q %s'%(t, gaps(s, st['c']).min(), st['E'], a, o1['runs'], ' '.join('%.4f'%z for z in st['x'][s.told])))
    p('END '+' '.join(sys.argv[1:]), '|', stop or 'done', 't %.4f gap %.4e least %.3e E/E0 %.5f W/E0 %.4f up %.1e book %.0e halved %d runs mean %.1f most %d bend/gap %.2f sec %.0f'%(t, gaps(s, st['c']).min(), low, st['E']/E0, W/E0, up, book, halved, np.mean(runs or [0]), max(runs or [0]), ratio, time.time()-t0), 'q', ' '.join('%.5f'%z for z in st['x'][s.told]), 'c', ' '.join('%.6f'%z for z in st['c'].ravel()))
