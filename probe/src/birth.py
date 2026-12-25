"""lev2 with strips: a piece [0,1] x [0,e(t)] of a coarse cell that opens and closes, with 3 hard rows (1, x, y moments on the piece) and, or not,
3 carriers (without them only 2 rows: the third depends on the first in a split cell): functions of the piece's own width on [0, 2e]. The old field is read as a function."""
from lev2 import *

def cary(y, e):
    """tent with its peak at e on [0,2e], and bubble on [0,e]; values and slopes"""
    v = np.zeros((2, len(y))); d = np.zeros_like(v)
    if e <= 0: return v, d
    t = y/e; m = (t > 0) & (t < 2); v[0] = (1-abs(t-1))*m; d[0] = np.sign(1-t)/e*m; m = (t > 0) & (t < 1); v[1] = 4*t*(1-t)*m; d[1] = (4-8*t)/e*m
    return v, d
def carx(x):
    b = 4*x*(1-x); db = 4-8*x; o = 2*x-1; return np.array([b, b*o]), np.array([db, db*o+2*b])
XI, YI = [0, 0, 1], [0, 1, 0]

class Rig2(Rig):
    strips = (); carriers = True
    def eps(s, t):      # opens at .8 with speed .47 up to .28, closes at 2.0
        e = min(.47*(t-.8), .47*(2.0-t)); return e if e > 1e-9 else 0.
    def tab(s, e, eo):
        br = np.unique(np.concatenate([[0, .5, 1], [e, 2*e, eo, 2*eo]])); br = br[np.r_[True, np.diff(br) > 1e-15]]
        y = np.concatenate([a+(b-a)*(G4x+1)/2 for a, b in zip(br, br[1:])]); wy = np.concatenate([(b-a)*G4w/2 for a, b in zip(br, br[1:])])
        x = np.concatenate([(G4x+1)/4, (G4x+1)/4+.5]); wx = np.concatenate([G4w/4]*2); k = lambda A, B: np.einsum('ia,jb->ijab', A, B)
        v, d = hier1(x); vy, dy = hier1(y); f = lambda A, B: k(A, B).reshape(25, -1).T
        H = f(v, vy), f(d, vy), f(v, dy); cx, dcx = carx(x)
        def car(e_):
            a, b = cary(y, e_); g = lambda A, B: np.array([np.outer(A[i], B[j]).ravel() for i, j in zip(XI, YI)]).T
            return g(cx, a), g(dcx, a), g(cx, b)
        X, Y = np.meshgrid(x, y, indexing='ij'); on = (Y.ravel() < e)
        q = np.array([on*1., on*12**.5*(X.ravel()-.5), on*12**.5*(Y.ravel()/max(e, 1e-300)-.5)]).T/max(e, 1e-300)**.5
        return np.outer(wx, wy).ravel(), H, car(e), car(eo), q
    def bstep(s, u, co, t, dt, U, X, th, tho, rate):
        """co: old carrier coefficients (strip, 3)"""
        e, eo = s.eps(t), s.eps(t-dt); on = e > 0; nf = s.nf; s.extra = []
        w, H, C, Co, q = s.tab(e, eo); P, Px, Py = H; c, cx, cy = C; oc, ocx, ocy = Co; W = w[:, None]; uu = np.zeros(2*s.nn); uu[s.free] = u
        E1 = np.zeros((s.N, 0)); D = np.zeros((0, 0)); g = np.zeros(0); add = np.zeros(s.N); addT = []; blocks = []
        tn = s.nodeth(th[0]); sc = np.sqrt(tn)
        for k, cl in enumerate(s.strips):
            nd = s.en[cl]; ox, oy = P@uu[nd], P@uu[nd+s.nn]+oc@co[k]; ev = s.ev[cl]; ok = ev >= 0
            add[ev[ok]] += (sc[ev[ok]])*(np.concatenate([0*nd, P.T@(w*(oc@co[k]))/dt])[ok])
            if s.tr:                                     # transport of the main functions by the carriers' part of the old field
                T = P.T@((w*(oc@co[k]))[:, None]*Py); T = .5*(T-T.T); F = np.zeros((50, 50)); F[:25, :25] = T; F[25:, 25:] = T; addT.append((cl, F))
            if not on: continue
            B = np.zeros((62, 6)); K = np.zeros((6, 6)); nu = s.nu
            Kc = c.T@(W*c)/dt+nu*(cx.T@(W*cx)+2*cy.T@(W*cy)); up = np.vstack([nu*Py.T@(W*cx), P.T@(W*c)/dt+nu*(Px.T@(W*cx)+2*Py.T@(W*cy))])
            dn = up.T.copy()
            if s.tr:
                a = (w*ox)[:, None]*cx+(w*oy)[:, None]*cy; b = (w*ox)[:, None]*Px+(w*oy)[:, None]*Py
                Kc = Kc+.5*(c.T@a-a.T@c); m = .5*(P.T@a-b.T@c); up[25:] += m; dn[:, 25:] -= m.T
            Xl, Yl = s.qx, s.qy
            xq = np.repeat(np.concatenate([(G4x+1)/4, (G4x+1)/4+.5]), len(w)//8); yq = None
            R = -np.hstack([(W*q).T@Px, (W*q).T@Py]); Rc = -(W*q).T@cy
            Qv = s.Qat(e, eo); Bc = -(Qv*w)@cy            # the cell's 12 rows seen by the carriers
            L = dict(up=up, dn=dn, Kc=Kc, R=R, Rc=Rc, Bc=Bc, g=c.T@(w*oy)/dt, ev=ev, er=s.er[cl]); blocks.append(L)
        return e, add, addT, blocks
    def Qat(s, e, eo):
        br = np.unique(np.concatenate([[0, .5, 1], [e, 2*e, eo, 2*eo]])); br = br[np.r_[True, np.diff(br) > 1e-15]]
        y = np.concatenate([a+(b-a)*(G4x+1)/2 for a, b in zip(br, br[1:])]); x = np.concatenate([(G4x+1)/4, (G4x+1)/4+.5])
        X, Y = [a.ravel() for a in np.meshgrid(x, y, indexing='ij')]; q = []
        for i in (0, 1):
            for j in (0, 1):
                m = (X//.5 == i) & (Y//.5 == j); q += [2.*m, 2*12**.5*2*(X-.25-.5*i)*m, 2*12**.5*2*(Y-.25-.5*j)*m]
        # same combinations as the rig's rows
        if not hasattr(s, 'cmb'):
            q0 = []
            for i in (0, 1):
                for j in (0, 1):
                    m = (s.qx//.5 == i) & (s.qy//.5 == j); q0 += [2.*m, 2*12**.5*2*(s.qx-.25-.5*i)*m, 2*12**.5*2*(s.qy-.25-.5*j)*m]
            s.cmb = (s.Q*s.w)@np.array(q0).T
        return s.cmb@np.array(q)
    def solve(s, data, rhs):
        if not s.strips: return super().solve(data, rhs)
        e, add, addT, bl = s.now; rhs = rhs+add; nf = s.nf
        for cl, F in addT:
            ev = s.ev[cl]; q = np.concatenate([np.where(ev >= 0, s.scv[np.maximum(ev, 0)], 0)]); G = F*q[:, None]*q[None, :]
            np.add.at(data := np.append(data, 0.), s.pv[cl].ravel(), G.ravel()); data = data[:-1]
        nr = 3 if s.carriers else 2; nb = 6 if s.carriers else 2; n = nb*len(bl); s.ce = np.zeros((len(s.strips), 3))
        if not n: return super().solve(data, rhs)
        U = np.zeros((s.N, n)); V = np.zeros((s.N, n)); K = np.zeros((n, n)); g = np.zeros(n)
        for k, L in enumerate(bl):
            ev, er = L['ev'], L['er']; ok = ev >= 0; q = np.where(ok, s.scv[np.maximum(ev, 0)], 0); qr = s.scr[er-nf]*(er != s.drop); a = nb*k; r = a+nb-nr
            R = L['R']*q
            U[ev[ok], r:r+nr] = R.T[ok, :nr]; V[ev[ok], r:r+nr] = R.T[ok, :nr]
            if s.carriers:
                U[ev[ok], a:a+3] = (L['up']*q[:, None])[ok]; V[ev[ok], a:a+3] = (L['dn']*q).T[ok]
                U[er, a:a+3] = L['Bc']*qr[:, None]; V[er, a:a+3] = L['Bc']*qr[:, None]
                K[a:a+3, a:a+3] = L['Kc']; K[r:r+3, a:a+3] = L['Rc']; K[a:a+3, r:r+3] = L['Rc'].T; g[a:a+3] = L['g']
        A = sp.csr_matrix((data, s.ix, s.ip), (s.N, s.N)); x0, _ = Rig.solve(s, data, rhs); Z = np.zeros((s.N, n))
        Z = np.column_stack([s.back(A, U[:, j].copy()) for j in range(n)]); S = K-V.T@Z; d = np.ones(n)
        y = d*np.linalg.solve(S*d[:, None]*d, d*(g-V.T@x0)); x = x0-Z@y
        r1 = A@x+U@y-rhs; r2 = V.T@x+K@y-g
        for k in range(len(bl)):
            if s.carriers: s.ce[k] = y[nb*k:nb*k+3]
        return x, max(np.abs(r1).max()/np.abs(rhs).max(), np.abs(r2*d).max()/np.abs(rhs).max())
    def back(s, A, b): s.ps.set_phase(33); return s.ps._call_pardiso(A, b).ravel()

def runb(rig, form, n, path=2.5, X0=(4.63, 6.13), Rp=2.6, Wd=1., stop=None):
    dt = 1./n; u = np.zeros(rig.nf); co = np.zeros((len(rig.strips), 3)); one = np.ones(rig.nc); F = []; E = []; mx = 0; old = None
    for i in range(1, int(round(path*n))+1):
        t = i*dt; r = min(t/.5, 1); U = (r*r*(3-2*r), 0.); X = (X0[0]+t, X0[1])
        if stop is not None and t > stop+1e-12: U = (0., 0.)
        if form == 'full': th = (one, 0*one); rate = 0
        else: kind, rate = FORMS[form]; th = rig.strength(X, Rp, Wd, kind)
        old = old or th; rig.now = rig.bstep(u, co, t, dt, U, X, th, old, rate); rig.scv = np.sqrt(rig.nodeth(th[0]))
        sr = np.ones((rig.nc, 12)); sr[:, 3:] = np.sqrt(th[0])[:, None]; rig.scr = sr.ravel()
        u, f, res = rig.step(u, X, U, dt, th[0], th[1], old[0], old[1], rate); old = th; co = rig.ce.copy(); mx = max(mx, res); F.append(f)
        # energy of the whole field, carriers included
        e = u@(rig.M@u); eps = rig.eps(t)
        if eps > 0 and rig.carriers:
            w, H, C, _, _ = rig.tab(eps, eps); uu = np.zeros(2*rig.nn); uu[rig.free] = u
            for k, cl in enumerate(rig.strips): v = C[0]@co[k]; e += (w*(2*(H[0]@uu[rig.en[cl]+rig.nn])*v+v*v)).sum()
        E.append(.5*e)
    return np.array(F), np.array(E), mx

if __name__ == '__main__':
    out, Re = sys.argv[1], float(sys.argv[2]); ns = [int(x) for x in sys.argv[3].split(',')]; f = open(out, 'w')
    for car in (True, False):
        rig = Rig2(Nc=12, Re=Re, transport=True, beta=float(sys.argv[4]) if len(sys.argv) > 4 else 100.); rig.strips = (8*12+7, 2*12+7); rig.carriers = car; rig.ce = np.zeros((2, 3))
        for n in ns:
            F0, E0, r0 = runb(rig, 'full', n); keep = rig.strips
            rig.strips = (); Fn, En, _ = runb(rig, 'full', n); rig.strips = keep
            def put(o): o.update(Re=Re, car=car, n=n); f.write(json.dumps(o)+'\n'); f.flush(); print(o, flush=True)
            o = stats(F0, Fn, n); o.update(form='strips alone', res=float(r0)); put(o)
            for m in ('snap', 'klin', 'kflat'):
                F, E, r = runb(rig, m, n); o = stats(F, F0, n); o.update(form=m, res=float(r)); put(o)
            for m in ('full', 'kflat'):
                F, E, r = runb(rig, m, n, stop=.7); i = int(np.ceil(.7*n))+1; q = np.diff(E[i:])/E[i:-1]
                put(dict(form=m+' energy', rises=int((q > 1e-12).sum()), steps=len(q), worst=float(q.max())))
