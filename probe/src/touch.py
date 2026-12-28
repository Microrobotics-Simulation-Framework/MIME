"""two rigid boxes that come together and part. python touch.py WHO h KIND out.jsonl [OPT=v,..]   WHO: form, ref
KIND: told  : the upper box at told gaps 1e-1 .. 1e-4, 0 (touching), under unit loads: speeds of both boxes, also with the slope of the gap (told_c: upper box turned, a corner touches)
      press_A : free boxes, density / step A; pushed together for 40 steps, pulled apart for 40; the places follow the answer. The contact is a law of its own (stored energy of rough surfaces, declared height B:
                force B0 (B/g - 1)^2 once the gap g is under B, endless at 0; press_A_deep starts at a gap of .015 with steps of .5, until the contact holds the load), solved in the same implicit step; the flow only sees the gap that is left."""
import sys, json, time, math, numpy as np, mscene as ms
from mscene import *
B, B0, FP, DT = .04, 20., 400., .08
def solver(who, h, opt):
    if who == 'ref': import mref; return lambda sc, old: mref.solve(sc, h, old)
    import mform_sf as m
    for q in opt.split(','):
        if '=' in q: a, b = q.split('='); m.OPT[a] = type(m.OPT[a])(float(b))
    return lambda sc, old: m.solve(sc, h, (.37, .21), old)
def speeds(o, sc):
    """(columns, bodies, 3): speed of the centroid and spin"""
    r = []
    for b in sc['bodies']:
        c = cen(np.array(b['poly'])); e = .05; v = o.flow(np.array([c, c+[e, 0], c-[e, 0]])); r.append(np.stack([v[:, 0, 0], v[:, 0, 1], (v[:, 1, 1]-v[:, 2, 1])/2/e], 1))
    return np.stack(r, 1)
def boxes(q):
    """places (x, y, angle) of both boxes -> polygons in the scene's own frame"""
    return [rot(bar(0, 0, 1.6, .5), q[0][2])+q[0][:2], rot(bar(0, 0, 1.2, .6), q[1][2])+q[1][:2]]
def told(solve, kind, out, tag):
    c = kind == 'told_c'
    for g in (.1, .03, .01, .003, .001, 3e-4, 1e-4, 0.):
        P = boxes([[2.9, 1.65, 0], [3.2, 2.2, .35*c]]); P[1] = P[1]+[0, 1.9+g-P[1][:, 1].min()]; sc = scene('told', PLAIN, [(p, mat(None)) for p in P]); t = time.time()
        try: o = solve(sc, None)
        except Exception as e: print(g, 'crash', repr(e)[-200:], flush=True); continue
        v = speeds(o, sc); d = dict(tag, g=g, v=v[:6].tolist(), sec=round(time.time()-t, 1), P=np.diag(o.P).tolist(), left=float(getattr(o, 'mark', 0) or 0)); out.write(json.dumps(d)+'\n'); out.flush(); print(g, 'load on the lower box alone, speeds apart (slide, open): %.3e %.3e' % tuple((v[0, 1]-v[0, 0])[:2]@np.array([[math.cos(.3), -math.sin(.3)], [math.sin(.3), math.cos(.3)]])), 'P', np.diag(o.P).round(6), flush=True)
def press(solve, a, out, tag, n=40, dt=DT, deep=False):
    q = np.array([[2.9, 1.65, 0], [2.9, 1.65+.25+.3+(.016 if deep else .08), .002 if deep else .03]]); dt = .5 if deep else dt; old = None; rho = a*dt; up = np.array([-math.sin(.3), math.cos(.3)]); R = np.array([[math.cos(.3), -math.sin(.3)], [math.sin(.3), math.cos(.3)]])
    for i in range(2*n):
        P = boxes(q); sc = scene('press', PLAIN, [(p, mat(None, rho=rho)) for p in P], fluid=mat(1., rho=rho), a=1/dt if a else 0.); F = FP*(-1 if i < n else 1); t = time.time(); o = solve(sc, old if a else None); v = speeds(o, sc); u0 = v[6]; M = v[:6]                     # answers to the six unit loads (x, y, spin on each) in room axes
        J = []                                                                 # contact points: the two lower corners of the upper box (pushed and pulled square to the lower box, on one line through the upper one's centroid) against the lower box's top side; and the lower box's two upper corners against the upper box's lower side
        L0, L1 = P[0], P[1]; pairs = [(1, L1[0], 0, L0[3], L0[2]), (1, L1[1], 0, L0[3], L0[2]), (0, L0[2], 1, L1[0], L1[1]), (0, L0[3], 1, L1[0], L1[1])]; G = []
        for k, y, j, s0, s1 in pairs:
            e = s1-s0; L = np.hypot(*e); e = e/L; nrm = np.array([-e[1], e[0]])*(1 if j == 0 else -1); z = (y-s0)@e
            if not -1e-9 <= z <= L+1e-9: continue
            row = np.zeros(6)
            for b, sg in ((k, 1), (j, -1)): rr = y-q[b][:2]; row[3*b:3*b+3] += sg*np.array([nrm[0], nrm[1], rr[0]*nrm[1]-rr[1]*nrm[0]])
            J.append(row); G.append((y-s0)@nrm)
        J, G = np.array(J).reshape(-1, 6), np.array(G); T = np.zeros((6, 6)); RI = np.eye(3); RI[:2, :2] = R                                  # scene frame -> room axes (turned by .3)
        W = np.zeros((6, 6)); s_ = [math.sqrt(area(p)) for p in P]
        for b in range(2):
            for m in range(3):
                x = np.zeros(6); x[3*b:3*b+3] = [1, 0, 0] if m == 0 else [0, 1, 0] if m == 1 else [0, 0, inert(P[b])/s_[b]**3]; T[3*b+m] = x                     # unit load m on body b as (force, torque) in room axes
        Tr = np.linalg.inv(T.T); RR = np.zeros((6, 6)); RR[:3, :3] = RR[3:, 3:] = RI; Mob = RR.T@(np.linalg.solve(T, M.reshape(6, 6))).T@RR; e_ = np.array([-math.sin(q[0][2]), math.cos(q[0][2])]); l_ = q[1][:2]-q[0][:2]; push = np.r_[-F*e_, -F*(l_[0]*e_[1]-l_[1]*e_[0]), F*e_, 0]; base = RR.T@u0.ravel()+Mob@push            # speeds = Mob x (forces, torques) in the scene's frame
        f = lambda g: np.where(g < B, B0*(B/g-1)**2, 0.); df = lambda g: np.where(g < B, 2*B0*(B/g-1)*B/g**2, 0.); Phi = lambda g: np.where(g < B, B0*(B*B/g+2*B*np.log(g/B)-g), 0.).sum()/dt
        Mi = np.linalg.inv(.5*(Mob+Mob.T)); en = lambda u: .5*(u-base)@Mi@(u-base)+Phi(G+dt*J@u) if (G+dt*J@u > 0).all() else np.inf; u = np.zeros(6)            # one smooth least-energy problem in the six speeds: Newton with halving
        for it in range(200):
            g1 = G+dt*J@u; r = Mi@(u-base)-J.T@f(g1); H = Mi+dt*J.T@(df(g1)[:, None]*J); du = -np.linalg.solve(H, r); s = 1.; E0 = en(u)
            if -(r@du) < 1e-18*abs(base@Mi@base): break
            while s > 1e-12 and not en(u+s*du) <= E0+1e-4*s*(r@du): s /= 2
            u = u+s*du
        lam = f(G+dt*J@u)
        if a: old = Total(o, RR@(push+J.T@lam), T)
        d = dict(tag, i=i, F=F, gap=G.tolist(), u=u.tolist(), contact=float(lam.sum()), sec=round(time.time()-t, 1), left=float(getattr(o, 'mark', 0) or 0)); out.write(json.dumps(d)+'\n'); out.flush(); print(i, 'gap %.5f %.5f' % (min(G, default=9), max(G, default=9)), 'closing %.4e' % (u[4]-u[1]), 'contact %.3f' % lam.sum(), 'spin %.2e' % (u[5]-u[2]), d['sec'], flush=True)
        for b in range(2): q[b] = q[b]+dt*u[3*b:3*b+3]
def inert(p):
    """integral of |x - c|^2 over a polygon"""
    c = cen(p); z = p-c; w = np.roll(z, -1, 0); k = z[:, 0]*w[:, 1]-z[:, 1]*w[:, 0]; return float((k*((z*z).sum(1)+(z*w).sum(1)+(w*w).sum(1))).sum()/12)
class Total:
    """the flow of the step: drive plus loads times their answers"""
    def __init__(s, o, f, T): s.o = o; s.c = np.r_[np.linalg.solve(T.T, f), 1.]
    def flow(s, X): return np.einsum('m,mnd->nd', s.c, s.o.flow(X))[None]
if __name__ == '__main__':
    who, h, kind = sys.argv[1], float(sys.argv[2]), sys.argv[3]; out = open(sys.argv[4], 'a'); opt = sys.argv[5] if len(sys.argv) > 5 else ''; S = solver(who, h, opt); tag = dict(who=who, h=h, kind=kind, opt=opt)
    if kind[:4] == 'told': told(S, kind, out, tag)
    else: press(S, float(kind.split('_')[1]), out, tag, deep='deep' in kind)
