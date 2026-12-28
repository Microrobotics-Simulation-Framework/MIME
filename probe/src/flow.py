"""One body in viscous fluid (viscosity 1), plane, lean form unchanged; one plain solve a step; all matter moved by one map read at the middle place.
form M: solve at the middle place of the step, repeated. form F: solve at the step's end, matter moved by the old flow's own full map, no repetition.
python flow.py OUT scene= rho= dt= form= """
import sys, json, time, math, copy, numpy as np, leanb as L, scenes as Z, carry as Ca
a = dict(scene='lea', rho='100', dt='.1', form='M', it='6', tol='1e-6', h='1', nq='12', off='.37,.21', T='', shift='0,0', start='half')
R_ = lambda t: np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
def rot(w, y): return w*np.stack([-y[:, 1], y[:, 0]], 1)
class Flow:
    """one solved flow at its own place: speeds anywhere in the room"""
    def __init__(s, S, C, q, U): s.S, s.C, s.q, s.U = S, C, q, U; s.f = L.old(S, C, U.reshape(1, 3))
    def __call__(s, X): return s.f(X)
def slopes(f, X, e=1e-5):
    d = [f(X+e*np.eye(2)[k])-f(X-e*np.eye(2)[k]) for k in (0, 1)]; return np.stack(d, 2)/(2*e)
def run(out=None, say=True, **kw):
    a_ = dict(a); a_.update(kw); rho, dt, h = float(a_['rho']), float(a_['dt']), float(a_['h']); M = a_['form'] in ('M', 'M2'); two = a_['form'] == 'M2'; start = a_['start'] == 'half'; off = np.array([float(v) for v in a_['off'].split(',')]); sc = Z.scene(a_['scene'], rho); b = sc['bodies'][0]; assert len(sc['bodies']) == 1; told = 'law' in b; room = np.array(sc['room'], float); sh = np.array(b['shape'], float); n = int(round(float(a_['T'] or sc['T'])/dt)); Mb = np.zeros((3, 3)) if told else Z.mass(b, rho); load = np.zeros(3) if told else np.array(b['load'], float); Ls = L.lengths(h, rho/dt); sf = np.r_[[float(v) for v in a_['shift'].split(',')], 0]
    poly = lambda q: sh@R_(q[2])+q[:2]; space = lambda q, A, w: L.Space([room, poly(q)], [q[:2]], off, h, A, w=w, nq=int(a_['nq']), Ls=Ls); pose = lambda t: Z.pose(b, t)+sf
    q0 = (pose(0.) if told else np.r_[b['c'], b['th']].astype(float)+sf); U = np.array(b['V'], float) if sc['start'] == 'slow' else np.zeros(3); S = space(q0, 0., None); C, F0 = S.solve(U.reshape(3, 1)); S0 = space(q0, 1., None) if rho else S; K = .5*rho*float(C[:, 0]@(S0.M@C[:, 0])) if rho else 0.; Kb = .5*float(U@Mb@U); E0 = max(K+Kb, 1e-300)
    prev = Flow(S, C[:, 0], q0, U); atend = True; old2 = None; phs = []; Q = None; rows = []; flows = []; t0 = time.time(); q = q0; first = True; ph0 = 0.
    def chord(p0, p1, c): w = 2*math.tan((p1[2]-p0[2])/2)/dt; d = p1[:2]-p0[:2]; m = np.array([-d[1], d[0]])*w/2; return np.r_[d/dt-(0 if c else m), w]      # speeds of a steady rigid field that takes p0 to p1
    for i in range(1, n+1):
        t = (i-1)*dt; info = {}; pr = prev; g = dt/2 if M and start and atend else dt; bd = two and i > 2; gs = g/1.5 if bd else g; keep = {}
        if M:
            guess = pr; Ug = pr.U.copy() if not told else None; Kold, Kbold = K, Kb
            for k in range(int(a_['it'])):
                if told: p1 = pose(t+dt); qm = .5*(q+p1); Um = chord(q, p1, True)
                else: qm = np.r_[q[:2]+dt/2*Ug[:2], q[2]+math.atan(dt*Ug[2]/2)]
                def w(X):
                    Y = X-dt/2*guess(X)
                    if atend: return pr(Y)
                    Z1 = Ca.middle(Y, pr, dt, tol=1e-8); b_ = pr(Z1); keep.setdefault('b', []).append((X, b_)); return b_ if not bd else (4*b_-old2(Ca.middle(2*Z1-Y, old2, dt, tol=1e-8)))/3
                keep.clear(); S = space(qm, rho/gs, w if rho else None); ph = qm[2]-q[2]+ph0
                wb = pr.U*[1, 1, math.cos(ph)]; wb = wb if not bd else (4*wb-old2.U*[1, 1, math.cos(ph+phs[-1])])/3; Un, C, F, s = solve(S, gs, Um if told else None, Mb, wb, load, rho); G = Flow(S, C, qm, Un); X = S.pts[0][::7]; ch = float(np.abs(G(X)-guess(X)).max()); guess = G; Ug = Un
                if ch < float(a_['tol']): break
            prev = guess; q = p1 if told else np.r_[q[:2]+dt*Un[:2], q[2]+2*math.atan(dt*Un[2]/2)]; ph0 = 0 if told else math.atan(dt*Un[2]/2); tm = t+dt/2; info = dict(it=k+1, ch=ch); Wb = wb; phs.append(ph); atend = False; old2 = pr
        else:
            if told: p1 = pose(t+dt); D = pr.C+0; W = chord(q, p1, False); x1 = pr.S.solve(np.eye(3))[0] if W is not None else 0; car = Flow(pr.S, pr.C+x1@(W-pr.U), q, W); Um = Z.rate(b, t+dt)
            else: car = pr; B = dt/2*pr.U[2]; d = np.linalg.solve(np.array([[1, B], [-B, 1]]), dt*pr.U[:2]); p1 = np.r_[q[:2]+d, q[2]+2*math.atan(B)]
            Wb = pr.U*[1, 1, math.cos(p1[2]-q[2])]; S = space(p1, rho/dt, (lambda X: pr(Ca.foot(X, car, dt)[0])) if rho else None); Un, C, F, s = solve(S, dt, Um if told else None, Mb, Wb, load, rho); prev = Flow(S, C, p1, Un); q = p1; tm = t+dt; Kold, Kbold = K, Kb
        dt_ = dt; K, Kw = s['K'], s['Kw']; Kb = .5*float(Un@Mb@Un); lost = K+Kw-s['m']+.5*float((Un-Wb)@Mb@(Un-Wb)); work = g*float((load+(F if told else 0))@Un); rub = g*s['D']; r = dict(t=tm, tend=t+dt, q=q.tolist(), U=Un.tolist(), F=(-F).tolist(), T=(Kw-Kold)/E0, lost=lost/E0, rub=rub/E0, gain=(K+Kb-Kold-Kbold-work+rub)/E0, E=(K+Kb)/E0, n=S.n, **info); rows.append(r); flows.append(prev)
        if two and rho and i > 1 and not told:
            X, V = S.pts; o_ = 0; e2 = 0.
            for x_, b_ in keep['b']: y = 2*S.vel(x_, C)-b_; e2 += .5*rho*float(V[o_:o_+len(x_)]*1. @ (y**2).sum(1)) if 0 else 0.; o_ += len(x_)
            by = {tuple(np.round(p, 12)): v for x_, b_ in keep['b'] for p, v in zip(x_, b_)}; B_ = np.array([by[tuple(np.round(p, 12))] for p in X]); y = 2*S.vel(X, C)-B_; ub = 2*Un-pr.U*[1, 1, math.cos(ph)]; Qn = .5*(K+Kb+.5*rho*float(V@(y**2).sum(1))+.5*float(ub@Mb@ub)); r['store'] = None if Q is None else (Qn-Q+rub-work)/E0; Q = Qn
        if say: print(('store %+.1e ' % r['store']) if r.get('store') is not None else '', '%.4f' % tm, 'F', np.round(-F, 4), 'U', np.round(Un, 4), 'T %+.1e lost %.1e gain %+.1e E %.5f' % (r['T'], r['lost'], r['gain'], r['E']), info, round(time.time()-t0), 's', flush=True)
        if out: json.dump(dict(args=a_, F0=(-F0[:, 0]).tolist() if told else None, rows=rows), open(out, 'w'))
    return rows, flows
def solve(S, g, U, Mb, wb, load, rho):
    x, F = S.solve(np.eye(3)); y, f0 = S.solve(np.zeros((3, 1)), 1.); f0 = f0[:, 0]; U = np.linalg.solve(F+Mb/g, Mb@wb/g+load-f0) if U is None else np.asarray(U, float); C = x@U+y[:, 0]; q = dict(D=float(C@(S.K@C)), K=0., Kw=0., m=0.)
    if S.M is not None and rho: q.update(K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
    return U, C, F@U+f0, q
if __name__ == '__main__': run(sys.argv[1], **dict(z.split('=') for z in sys.argv[2:]))
