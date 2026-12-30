"""jm.py: this judge's march of one told rigid body through any form's public door, solve(scene, cell) -> P, at(x). rule=2 (used): second-order backward rule, one solve a step; rule=1: plain backward step. The water's old speed is read where it left (4-stage path in the flow that rides with the body, true pose and speed at every instant), then the form's own solve.
The ledger is the judge's: sums of 1/2 rho u^2, of the carried flow and of the rubbing over a fitted mesh of his own, from the speeds the form gives out. python jm.py FORM NAME OUT dt=.05 cell=1 [hard=1] [fault=0] [T=]"""
import sys, os, json, time, importlib, resource, multiprocessing as mp, numpy as np
if len(sys.argv) > 1 and sys.argv[1] == "F": import truth9, ref8, pypardiso           # before the others, else the libraries clash
import scene8, jscn, march as W, fem8
MOD = dict(C='form1c', B='form1b', S='strform', A='joi8')
class Stand(scene8.Scene):
    def __init__(s, P, rest, q, room, al, w):
        super().__init__(dict(name='step', kind='dense', room=list(room), rho=al, bodies=[dict(outline=P.tolist(), rest=rest.tolist(), pose=dict(type='rigid', c=[float(v) for v in q[:2]], th=float(q[2])), stiff='rigid', rho=0.)], loads=[])); s.w, s.q = w, q; s.names = ['old', '0x', '0y', '0t']; s.A = scene8.area(P)
    def force(s, j, x, lab):
        o = np.zeros((len(x), 2))
        if j == 0:
            k = np.flatnonzero(lab == -1)
            if len(k) and s.w is not None: o[k] = s.rho0*(s.w(x[k]) if mp.current_process().daemon else W.pmap(s.w, x[k], 1500))
            return o
        k = lab == 0; y = x[k]-s.q[:2]; o[k] = np.stack([-y[:, 1], y[:, 0]], 1)/s.A[2] if j == 3 else np.array([j == 1, j == 2])/s.A[0]; return o
class Flow(W.Flow):
    def raw(s, X): return np.asarray(s.f(X))@s.c
def quad(P, room, al, f=1.):
    """the judge's points in the water: triangles fitted to the body, thin at it"""
    p, e, lab = fem8.mesh([P], room, 3., f, al**-.5, most=.3, corner=.006); t = p[e[lab < 0][:, :3]]; x, w = fem8.rule(4); a = t[:, 0]; J = np.stack([t[:, 1]-a, t[:, 2]-a], 2); d = abs(np.linalg.det(J)); return (a[:, None]+np.einsum('eij,qj->eqi', J, x)).reshape(-1, 2), (d[:, None]*w).ravel()
class Thin:
    """the stripped coat with round 8's thinner points (its own are 2.5 million here); functions, laws and settings its own"""
    @staticmethod
    def solve(S, cell):
        b = S.bodies[0]; al = S.rho0; f = W.Str([dict(poly=b.outline, mu=None, th=b.pose.th)], S.room, al, cell); m = lambda x, t: S.where(x)
        def loads(x, t): return [S.force(j, x, t) for j in (1, 2, 3)]
        C, F, inf = W.minimum(f, np.array([0., al]), np.array([0., 1.]), None if S.w is None else W.pmap(S.w, f.x, 1500), loads); at = lambda X: (lambda r: np.stack([r[0]@C, r[1]@C], 1))(f.rows(X)); return dict(P=F.T@C, n=inf['n'], pts=len(f.x), at=at, warn=[] if inf['res'] < 1e-6 else ['rest %.0e' % inf['res']], form=f)
class Fit:
    """control: a fitted mesh (triangles, degree 3) in the form's place, through the same door and the same march: what is left is the march's own error"""
    @staticmethod
    def solve(S, cell):
        import truth9, ref8; S.loads = [None]*4; F = truth9.solve(S, 1.45); N = [ref8.Now(F, F.u[:, j]) for j in range(4)]; return dict(P=F.P, n=2*F.N, pts=0, at=lambda X: np.stack([f(np.clip(X, 1e-9, S.room-1e-9)) for f in N], 2), warn=[] if F.last < 1e-6 else ['last %.0e' % F.last])
def per_point(f, S, x):
    try:
        try: r = f.rows(x, S.where(x))
        except TypeError: r = f.rows(x)
        a = r[0] if not isinstance(r[0], (list, tuple)) else r[0][0]; a = abs(a)+abs(r[1]) if not isinstance(r[0], (list, tuple)) else a; a = a.tocsr() if hasattr(a, 'tocsr') else a; k = np.asarray((a != 0).sum(1)).ravel(); return int(k.max())
    except Exception as ex: return None
def run(form, d, out, dt=.05, cell=1., fault=0., T=None, mid=1, rule=2):
    m = jscn.march(d); room = np.array(m['room']); rho = m['rho']; rest = m['bodies'][0]['rest']; pos, told = m['pose'], m['rate']; M = Thin if form == 'S' else Fit if form == 'F' else importlib.import_module(MOD['S' if form == 'So' else form]); hard = np.ones(1, bool); poly = lambda q: rest@W.rot(q[2]).T+q[:2]
    F0 = Flow(None, None, [pos(0.)], np.zeros(3), [poly(pos(0.))], hard, room); Fm = None; E0 = G0 = 0.; R = []; t0 = time.time()
    for i in range(1, int(round((T or m['T'])/dt))+1):
        t = (i-1)*dt; q = pos(t+dt); P = poly(q)
        def path(X, tau):
            p, V = [pos(t+tau)], [told(t+tau)]; a = F0.moved(X, p, V); return a if Fm is None else a+(dt/2/dt)*(a-Fm.moved(X, p, V))
        two = rule == 2 and i > 1; al = rho/dt*(1.5 if two else 1.)
        def carried(X, both=False):                # what the water brings: u(t) where it was a step ago, u(t - dt) where it was two ago (rule 2: 2 w1 - w2/2 over 3/2)
            if mid: k = F0.moved(X, [q], [told(t+dt)]); Y = X-dt*path(X-dt/2*k, dt/2)
            else: Y = W.ride(X, path, dt, dt)
            w1 = (1+fault)*F0.at(Y)
            if not two: return np.c_[w1, w1] if both else w1
            w2 = (1+fault)*Fm.at(X-2*dt*F0.moved(X-dt*k, [pos(t)], [told(t)])) if Fm is not None else 0*w1
            return np.c_[w1, w2] if both else (2*w1-.5*w2)/1.5
        w = None if i == 1 else carried
        S = Stand(P, rest, q, room, al, w); r = M.solve(S, cell); K = np.asarray(r['P'], float); lam = np.linalg.solve(K[1:, 1:], told(t+dt)-K[1:, 0]); F1 = Flow(r['at'], np.r_[1., lam], [q], told(t+dt), [P], hard, room); ts = time.time()-t0
        x, wt = quad(P, room, rho/dt); u = W.pmap(F1.at, x, 3000); E = .5*rho*float(wt@(u**2).sum(1)); en = lambda v: .5*rho*float(wt@(v**2).sum(1)); Z = np.zeros((len(x), 4)) if w is None else W.pmap(lambda X: carried(X, True), x, 1500); w1, w2 = Z[:, :2], Z[:, 2:]; H = en(w1); G = (en(u)+en(2*u-w1))/2; HG = (en(w1)+en(2*w1-w2))/2; e = 2e-6; g = [(W.pmap(F1.raw, x+v, 3000)-W.pmap(F1.raw, x-v, 3000))/(2*e) for v in (np.array([e, 0]), np.array([0, e]))]; ux, uy = g; D = dt*float(wt@(2*ux[:, 0]**2+2*uy[:, 1]**2+(uy[:, 0]+ux[:, 1])**2))
        row = dict(t=t+dt, q=q.tolist(), F=lam.tolist(), E=E, W=dt*float(lam@told(t+dt)), D=D, H=H, G=G, HG=HG, n=int(r['n']), pts=int(r['pts']), steps=r.get('steps'), pp=per_point(r['form'], S, x[::97]) if 'form' in r else None, warn=[str(v)[:120] for v in (r.get('warn') or [])], qpts=len(x), sec=round(time.time()-t0)); R.append(row)
        if i == 1 or t+dt > (T or m['T'])-1e-9: y, z = quad(P, room, rho/dt, .7); row['Efine'] = .5*rho*float(z@(W.pmap(F1.at, y, 3000)**2).sum(1))
        print({k: (np.round(v, 4).tolist() if k in ('F', 'q') else float('%.6g' % v) if isinstance(v, float) else v) for k, v in row.items()}, 'left %.2e gain %.2e own gain %.2e own loss %.2e' % (row['W']-D-(E-E0), H-E0, HG-G0, row['W']-D-(G-HG)), '%.1f GiB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
        Fm, F0, E0, G0 = F0, F1, E, G; json.dump(dict(form=form, d=d, dt=dt, cell=cell, fault=fault, mid=mid, rule=rule, rows=R), open(out, 'w'))
if __name__ == '__main__': a = sys.argv[1:]; o = {k: float(v) for k, v in (z.split('=') for z in a[3:])}; h = o.pop('hard', 0); run(a[0], jscn.load(a[1], h), a[2], **o)
