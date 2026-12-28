"""discs that change volume in a room: scenes, laws, the one time driver for every code"""
import json, math, sys, time, traceback
import numpy as np, mf
T0 = 1.; RHO = 1.; LAW = 300.
L, H, back, ROOM = mf.L, mf.H, mf.back, mf.ROOM
UP = np.array([-mf.S_, mf.C_]); AL = np.array([mf.C_, mf.S_])          # along the wall, away from the wall
class Case:
    """name: kind_motion_gap. kind o: room open at both short sides, one disc. x: closed room, a second disc swells by what the first loses; n: the same, gap between the discs. Fourth part: radius. r: exact radial flow, the room's sides move with it. motion c: centre held, f: free (no force, no torque)"""
    def __init__(s, name, bad=1.):
        s.name = name; k, m, g, *z = name.split('_'); a = float(z[0]) if z else 1.; near = k == 'n'; k = 'x' if near else k; s.rough = k == 's'; k = 'r' if k == 's' else k; s.kind, s.free, s.gap = k, m == 'f', float(g); s.nb = 2 if k == 'x' else 1; s.bad = bad
        s.c = np.array([back(3.1 if k != 'x' else 2.1, a+s.gap)]+([back(4.9, 2.7)] if k == 'x' else []), float) if not near else np.array([back(2.3, 2.5), back(3.1+a+s.gap, 2.5)]); s.R = np.array([a, .8][:s.nb]); s.A0 = math.pi*s.R**2
        s.sgn = np.array([1., -1.][:s.nb]); s.q0 = -(.3 if k == 'r' else .31 if m == 'f' or s.gap > .2 else .33 if k == 'x' else .5 if s.gap < .03 else .37)*s.A0[0]/T0; s.m = 3*s.nb+1
    def scene(s, c, R):
        e = [[*ROOM[3], *ROOM[0]], [*ROOM[1], *ROOM[2]]] if s.kind == 'o' else []
        return dict(name='s', group='s', rho=RHO, wall=dict(hull=ROOM, blocks=[], rooms=[ROOM], ends=e), solids=[dict(body=k, ref=c[k].tolist(), disc=[*c[k].tolist(), float(R[k])], rim=[], conv=[]) for k in range(s.nb)], paths=[dict(v=[0]*3, a=[0]*3, om=0., ph=0.)]*s.nb, probe=[], travel=1.)
def star(X, c):
    """exact radial flow of a unit source at c: values (2, n), slopes (ux, uy, vx, vy)"""
    y = X-c; r2 = (y*y).sum(1); k = 1/(2*math.pi*r2); x, z = y.T; return np.stack([x, z])*k, np.stack([1-2*x*x/r2, -2*x*z/r2, -2*x*z/r2, 1-2*z*z/r2])*k
def inner(X, c, R, q, sw):
    """speed inside a disc: rigid motion and an even source that gives sw of volume a time"""
    y = X-c; return np.stack([q[0]-q[2]*y[:, 1], q[1]+q[2]*y[:, 0]], 1)+y*(sw/(2*math.pi*R*R))
PR = np.array([back(s, t) for s in (.6, 3.1, 5.9) for t in (.3, 2.9, 4.3)]+[back(1.7, .15), back(4.4, .2)])
def run(cs, mk, h, off, steps, rho=RHO, out=None, stop=None):
    """mk(cs, c, R, h, off, alpha, dt, prev) -> object with G, g0 (work rows of the motions x, y, spin of each disc and of the swelling), finish(q), Q, vel(X), marks"""
    dt = T0/steps; c = cs.c.copy(); A = cs.A0.copy(); prev = None; rows = []; K = sum(LAW/a for a in A); un = [3*cs.nb]; t0 = time.time()
    if cs.free: un = list(range(3*cs.nb))+un
    n1 = steps if stop is None else stop
    for n in range(n1+1):
        R = np.sqrt(A/math.pi); s = mk(cs, c, R, h, off, 0. if n == 0 else rho/dt, dt, prev)
        q = np.zeros(cs.m)
        if cs.kind == 'r': q[3] = cs.q0
        else: K = sum(LAW/a for a in A); M = s.G[np.ix_(un, un)].copy(); b = -s.g0[un]; M[-1, -1] += K; b[-1] += K*cs.q0*(cs.bad if cs.bad > 1 else 1.); q[un] = np.linalg.solve(M, b)
        s.finish(q); F = s.G@q+s.g0; w = s.vel(PR)
        if cs.kind == 'r' and n: ap = Rold[0]; a = R[0]; e = cs.q0*float(exact(cs, c[0], a)); e += rho/dt*(cs.q0/(2*math.pi)*math.log(ap/a)-cs.q0*(ap*ap-a*a)/(4*math.pi*ap*ap)); ue = star(PR, c[0])[0].T*cs.q0; m = np.hypot(*(PR-c[0]).T) > a; x = dict(Fe=e, ue=float(np.sqrt((((w-ue)[m])**2).sum()/(ue[m]**2).sum())))
        else: x = {}
        rows.append(dict(n=n, A=A.tolist(), c=c.ravel().tolist(), q=q.tolist(), F=F.tolist(), Q=np.asarray(s.Q).tolist(), u=np.nan_to_num(w).ravel().tolist(), warn=bool(s.warn), marks=s.marks, nun=int(s.nun), extra=int(getattr(s, 'nadd', 0)), **x))
        if out: out.write(json.dumps(rows[-1])+'\n'); out.flush()
        Rold = R; prev = s; c = c+dt*q[:3*cs.nb].reshape(-1, 3)[:, :2]; A = A+dt*q[-1]*cs.sgn
        if n in (1, 2, 5) or n % 50 == 0: print(cs.name, n, round(time.time()-t0, 1), 's', flush=True)
    return rows
def exact(cs, c, a):
    """2 D:D of the unit radial flow over the room outside the disc: all the plane minus what lies beyond the four sides"""
    P = np.array(ROOM); g, w = np.polynomial.legendre.leggauss(40); o = 1/(math.pi*a*a)
    for p, q in zip(P, np.roll(P, -1, 0)):
        f0 = math.atan2(*(p-c)[::-1]); d = (math.atan2(*(q-c)[::-1])-f0) % (2*math.pi); t = f0+d*(g+1)/2; n = np.array([(q-p)[1], -(q-p)[0]])/np.hypot(*(q-p)); r = ((p-c)@n)/(np.cos(t)*n[0]+np.sin(t)*n[1]); o -= (w*d/2/(2*math.pi**2*r*r)).sum()
    return o
