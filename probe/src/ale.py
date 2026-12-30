"""Method 1: fitted triangles that move with the bodies, order p speed and p-1 pressure, second-order variable steps, full equations.
python ale.py OUT scene=str rho=1000 dt=.005 q=1.5 p=4 h=.35 lay=.02 eps=.01"""
import sys, json, time, numpy as np
import ngsolve as ng
from ngsolve import dx, InnerProduct as IP, Sym, Grad, div, CF, x as X_, y as Y_
from netgen.occ import WorkPlane, OCCGeometry
from netgen.meshing import MeshingParameters
import scenes as sn
ng.ngsglobals.msg_level = 0
PAD = .8       # r7lng: long ways: the sheet moves stiffly this far round the body, else its outline bends
A = dict(scene='str', rho='1000', dt='.005', q='1.15', p='4', h='.35', lay='.02', eps='.01', T='', mid='', every='1', carry='1', inv='umfpack', grade='.25', rep='.025', t1='1e-4', gd='0')


def face(s):
    if s[0] == 'disc': return WorkPlane().MoveTo(s[1], s[2]).Circle(s[3]).Face()
    w = WorkPlane().MoveTo(*s[0])
    for a in s[1:]: w = w.LineTo(*a)
    return w.Close().Face()
def sides(s):
    if s[0] == 'disc': a = np.linspace(0, 2*np.pi, 241); P = np.stack([s[1]+s[3]*np.cos(a), s[2]+s[3]*np.sin(a)], 1); return [(P[i], P[i+1], False) for i in range(240)]
    P = np.array(s, float); n = len(P); e = np.roll(P, -1, 0)-P; f = np.roll(e, 1, 0); tu = abs(np.arctan2(f[:, 0]*e[:, 1]-f[:, 1]*e[:, 0], (e*f).sum(1))) > .3; return [(P[i], P[(i+1) % n], (tu[i], tu[(i+1) % n])) for i in range(n)]
def dseg(x, a, b): d = b-a; t = np.clip(((x-a)@d)/(d@d), 0, 1); return float(np.hypot(*(x-a-t*d)))
def polys(sc, Q): return [sn.turned(b['shape'], q) for b, q in zip(sc['bodies'], Q)]


def mesh(sc, Q, h, lay, eps, grade, p):
    O = [sc['room']]+polys(sc, Q); F = face(O[0]); L = [sides(s) for s in O]
    for s in O[1:]: F = F-face(s)
    for e in F.edges:
        a, b = e.parameter_interval; v = e.Value((a+b)/2); v = np.array([v.x, v.y]); d = [min(dseg(v, z[0], z[1]) for z in l)*(1 if s[0] != 'disc' else 1) for s, l in zip(O, L)]
        k = int(np.argmin(d)); e.name = 'w' if k == 0 else 'b%d' % (k-1)
    mp = MeshingParameters(maxh=h, grading=grade)
    for k, l in enumerate(L):
        for a, b, cor in l:
            n = np.hypot(*(b-a)); u = 0.
            while True:
                x = a+u*(b-a); g = min(dseg(x, z[0], z[1]) for m, o in enumerate(L) if m != k for z in o); w = min(h, lay*(1 if k else 2), g/2.5)
                if k and cor and any(cor): w = min(w, max(eps*n, .4*min(u if cor[0] else 9, 1-u if cor[1] else 9)*n))
                mp.RestrictH(x=float(x[0]), y=float(x[1]), z=0, h=float(w))
                if u >= 1: break
                u = min(1., u+.5*w/n)
    m = ng.Mesh(OCCGeometry(F, dim=2).GenerateMesh(mp)); m.Curve(p if any(s[0] == 'disc' for s in O) else 1); return m


class Move:
    """mesh carried from the pose Q0: a stiffened elastic sheet, four answers a body, combined"""
    def __init__(s, m, Q0, p, sc):
        s.m, s.Q0 = m, np.array(Q0); nb = len(Q0); V = ng.VectorH1(m, order=p, dirichlet='.*'); u, v = V.TnT(); st = 1/ng.specialcf.mesh_size
        a = ng.BilinearForm(V, symmetric=True); a += st*(2*IP(Sym(Grad(u)), Sym(Grad(v)))+.5*div(u)*div(v))*dx; a.Assemble(); inv = a.mat.Inverse(V.FreeDofs(), inverse='sparsecholesky'); s.V = V; s.G = []
        for k in range(nb):
            x, y = X_-Q0[k][0], Y_-Q0[k][1]
            for c in (CF((1, 0)), CF((0, 1)), CF((x, y)), CF((-y, x))):
                g = ng.GridFunction(V); g.Set(m.BoundaryCF({'b%d' % k: c}, default=CF((0, 0))), definedon=m.Boundaries('.*')); r = g.vec.CreateVector(); r.data = -a.mat*g.vec; g.vec.data += inv*r; s.G.append(g)
        r = sc['room']; R = np.array(r) if r[0] != 'disc' else None
        if nb == 1 and R is not None and len(R) == 4 and np.all((R == R.min(0)) | (R == R.max(0))):       # shifts of one body in an upright room: each direction stretched by itself, walls slide in themselves
            lo, hi = R.min(0), R.max(0); q = polys(sc, Q0)[0]; q = np.array(q) if q[0] != 'disc' else np.array([[q[1]-q[3], q[2]-q[3]], [q[1]+q[3], q[2]+q[3]]]); a, b = q.min(0)-PAD, q.max(0)+PAD
            for i, z in enumerate((X_, Y_)):
                w = ng.IfPos(a[i]-z, (z-lo[i])/(a[i]-lo[i]), ng.IfPos(z-b[i], (hi[i]-z)/(hi[i]-b[i]), 1.)); s.G[i].Set(CF((w, 0)) if i == 0 else CF((0, w)))
    def at(s, Q, g=None):
        g = g or ng.GridFunction(s.V); g.vec[:] = 0
        for k, q in enumerate(Q):
            d = q-s.Q0[k]
            for c, z in zip((d[0], d[1], np.cos(d[2])-1, np.sin(d[2])), s.G[4*k:4*k+4]): g.vec.data += float(c)*z.vec
        return g


class Run:
    def __init__(o, sc, a, Qmid):
        o.sc, o.a = sc, a; o.p = p = int(a['p']); o.rho = sc['rho']; o.nb = len(sc['bodies']); o.m = mesh(sc, Qmid, float(a['h']), float(a['lay']), float(a['eps']), float(a['grade']), p); o.mv = Move(o.m, Qmid, max(1, p if any(b['shape'][0] == 'disc' for b in sc['bodies']) or sc['room'][0] == 'disc' else 1), sc)
        V = ng.VectorH1(o.m, order=p, dirichlet='.*'); P = ng.H1(o.m, order=p-1); o.X = V*P; o.free = o.X.FreeDofs(); o.free[V.ndof] = False; o.nv = V.ndof; o.D = [ng.GridFunction(o.mv.V) for _ in range(3)]; o.W = ng.GridFunction(o.mv.V); o.us = ng.GridFunction(o.X); o.C = float(a['carry'])
        o.J = ng.Integrate(CF(1), o.m, element_wise=True).NumPy().copy()
    def lifts(o, Q):
        L = []
        for k in range(o.nb):
            for c in (CF((1, 0)), CF((0, 1)), CF((-(Y_-Q[k][1]), X_-Q[k][0]))):
                g = ng.GridFunction(o.X); g.components[0].Set(o.m.BoundaryCF({'b%d' % k: c}, default=CF((0, 0))), definedon=o.m.Boundaries('.*')); L.append(g)
        return L
    def solve(o, D, Q, a0, hist, us, W, U, slow=False):
        """rho(a0 u + hist) + rho (us-W).grad u - div stress = 0; hist field on the moving mesh; U told speeds or None where free with (mass matrix a0 M, right side)"""
        rho = 0. if slow else o.rho; m = o.m; m.SetDeformation(D); (u, r), (v, s) = o.X.TnT(); K = ng.BilinearForm(o.X); f = (2*IP(Sym(Grad(u)), Sym(Grad(v)))-div(v)*r-div(u)*s)
        if rho: f = f+rho*(a0*u*v)+(rho*o.C*IP(Grad(u)*(us.components[0]-W), v) if o.C else -rho*IP(Grad(u)*W, v))
        if rho and float(o.a['gd']): f = f+float(o.a['gd'])*rho*div(u)*div(v)
        K += f*dx(bonus_intorder=1); K.Assemble(); inv = K.mat.Inverse(o.free, inverse=o.a['inv']); l = ng.LinearForm(o.X)
        if rho and hist is not None: l += -rho*(hist.components[0]*v)*dx(bonus_intorder=1)
        l.Assemble(); L = o.lifts(Q); r = l.vec.CreateVector()
        def go(g, l):
            for _ in range(1): r.data = (l.vec if l else 0*r)-K.mat*g.vec; g.vec.data += inv*r
            return g
        def F(g, l):
            r.data = K.mat*g.vec
            if l: r.data -= l.vec
            return -np.array([IP(r, z.vec) for z in L])
        fr = np.repeat([U[k] is None or isinstance(U[k], tuple) for k in range(o.nb)], 3); w = np.zeros(3*o.nb)
        for k in range(o.nb):
            if not fr[3*k]: w[3*k:3*k+3] = U[k]
        g = ng.GridFunction(o.X)
        for c, z in zip(w, L): g.vec.data += float(c)*z.vec
        g = go(g, l); G = F(g, l)
        if fr.any():
            ix = np.flatnonzero(fr); E = []
            for i in ix: e = ng.GridFunction(o.X); e.vec.data = L[i].vec; E.append(go(e, None))
            B = np.array([F(e, None) for e in E]).T; Mm = np.zeros((3*o.nb,)*2); R = np.zeros(3*o.nb)
            for k in range(o.nb):
                if fr[3*k]: Mm[3*k:3*k+3, 3*k:3*k+3], R[3*k:3*k+3] = U[k]
            c = np.linalg.solve(Mm[np.ix_(ix, ix)]-B[ix], R[ix]+G[ix]); w[ix] = c; G = G+B@c
            for z, e in zip(c, E): g.vec.data += float(z)*e.vec
        m.UnsetDeformation(); return g, w.reshape(-1, 3), G.reshape(-1, 3)
    def energy(o, D, g):
        u = g.components[0]; o.m.SetDeformation(D); k = .5*o.rho*ng.Integrate(u*u, o.m, order=2*o.p+1); d = ng.Integrate(2*IP(Sym(Grad(u)), Sym(Grad(u))), o.m, order=2*o.p); e = ng.Integrate(div(u)**2, o.m, order=2*o.p)**.5; j = (ng.Integrate(CF(1), o.m, element_wise=True).NumPy()/o.J).min(); o.m.UnsetDeformation(); return k, d, e, j


def grid(ev, T, dt, q, rep, t1):
    """steps: after each event small ones growing by q, then even; every multiple of rep is met"""
    t = [0.]
    for a, b in zip(ev, ev[1:]+[T]):
        n = 1
        while dt/q**n > t1: n += 1
        s = dt/q**np.arange(n, 0, -1.); S = s.sum(); c = np.ceil(S/dt-1e-9)*dt; s = s*c/S if S < c*(1+1e-9) else s; k = int(round((b-a-c)/dt)); t += list(a+np.cumsum(s))+list(a+c+(b-a-c)/k*np.arange(1, k+1))
    return np.array(t)


def path(sc, a, Qmid, T, say=True):
    o = Run(sc, a, Qmid); B = sc['bodies']; nb = o.nb; t0 = time.time(); ev = [e for e in sn.events(sc) if e < T-1e-9]; tt = grid(ev, T, float(a['dt']), float(a['q']), 0, float(a['t1'])); isf = ['free' in b for b in B]; M = [sn.mass(b, o.rho) if 'free' in b else np.zeros((3, 3)) for b in B]
    if say: print('elements', o.m.ne, 'unknowns', o.X.ndof, 'steps', len(tt)-1, 'mesh s', round(time.time()-t0, 1), flush=True)
    Q = np.array([[*b['c'], b['th']] for b in B], float); U = np.array([b['V'] if f else sn.rate(b, 0.) for b, f in zip(B, isf)], float); o.mv.at(Q, o.D[0])
    if sc['start'] == 'slow': g, _, F0 = o.solve(o.D[0], Q, 0, None, None, None, list(U), slow=True)
    else: g = ng.GridFunction(o.X); F0 = np.zeros((nb, 3)); U = U*0 if not any(isf) else np.array([b['V'] if f else [0, 0, 0] for b, f in zip(B, isf)], float)
    k, d, e, j = o.energy(o.D[0], g); KB = lambda U: sum(.5*u@m@u for u, m in zip(U, M)); rows = [dict(t=0., Q=Q.tolist(), U=U.tolist(), F=F0.tolist(), K=k, Kb=KB(U), D=d, P=0., div=e, J=j)]
    h1 = ng.GridFunction(o.X); u1, u2 = g, None; Q1, Q2, U1, U2 = Q, None, U, None; D1, D2 = o.D[0], None; since = 0; hist = ng.GridFunction(o.X); tol = 1e-9
    for n in range(1, len(tt)):
        t = tt[n]; dt = t-tt[n-1]
        if any(abs(tt[n-1]-e) < tol for e in ev): since = 0
        since += 1; two = since > 2; w = dt/(tt[n-1]-tt[n-2]) if n > 1 else 0.
        a0, a1, a2 = ((1+2*w)/(1+w)/dt, -(1+w)/dt, w*w/(1+w)/dt) if two else (1/dt, -1/dt, 0.); Q = np.zeros((nb, 3)); X = [None]*nb
        for k_, b in enumerate(B):
            if isf[k_]: Q[k_] = Q1[k_]+dt*((1+w/2)*U1[k_]-w/2*U2[k_] if since > 1 and U2 is not None else U1[k_]); ld = np.array(b['load']); X[k_] = (a0*M[k_], ld-M[k_]@(a1*U1[k_]+(a2*U2[k_] if two else 0)))
            else: Q[k_] = sn.pose(b, t); X[k_] = sn.rate(b, t)
        D = [z for z in o.D if z is not D1 and z is not D2][0]; o.mv.at(Q, D); o.W.vec.data = a0*D.vec+a1*D1.vec; hist.vec.data = a1*u1.vec
        if two: o.W.vec.data += a2*D2.vec; hist.vec.data += a2*u2.vec; o.us.vec.data = (1+w)*u1.vec-w*u2.vec
        else: o.us.vec.data = u1.vec
        g, U, F = o.solve(D, Q, a0, hist, o.us, o.W, X); k, d, e, j = o.energy(D, g); P = -float((F*U).sum())+0.
        rows.append(dict(t=float(t), Q=Q.tolist(), U=U.tolist(), F=F.tolist(), K=k, Kb=KB(U), D=d, P=P, div=e, J=j)); u2, u1, Q2, Q1, U2, U1, D2, D1 = u1, g, Q1, Q, U1, U, D1, D
        if say and (n % max(1, len(tt)//15) == 0 or n < 4): print('%.5f F %s U %s K %.4f D %.3f div %.1e J %.2f %ds' % (t, np.round(F, 3).tolist(), np.round(U, 4).tolist(), k, d, e, j, time.time()-t0), flush=True)
        if j < .02 or not np.isfinite(F).all(): raise RuntimeError('mesh folded or run lost at %g' % t)
    return dict(rows=rows, unknowns=o.X.ndof, elements=o.m.ne, sec=time.time()-t0)


def middle(sc, a, T):
    """pose half way: from the law, or for a free body from a rough run"""
    B = sc['bodies']; Q0 = [[*b['c'], b['th']] for b in B]
    if any('free' in b for b in B):
        c = dict(a, p='3', h='.5', lay='.12', eps='.05', dt='.02', q='2', t1='1e-4'); G = [(np.array(q)+(.35*T*np.array(b['V']) if 'free' in b else sn.pose(b, T/2)-q)).tolist() for q, b in zip(Q0, B)]; r = path(sc, c, G, T, False)['rows']; return [((np.array(x)+np.array(y))/2).tolist() for x, y in zip(r[0]['Q'], r[-1]['Q'])]
    P = [np.array([sn.pose(b, t) for b in B]) for t in np.linspace(0, T, 41)]; return ((np.min(P, 0)+np.max(P, 0))/2).tolist()


if __name__ == '__main__':
    a = dict(A)
    for z in sys.argv[2:]:
        k, v = z.split('='); assert k in a, k; a[k] = v
    sc = sn.scene(a['scene'], float(a['rho'])); T = float(a['T'] or sc['T']); mid = middle(sc, a, T); print(a, 'middle', np.round(mid, 3).tolist(), flush=True); r = path(sc, a, mid, T); r.update(args=a, scene=sc, method='ale'); json.dump(r, open(sys.argv[1], 'w')); print('done', round(r['sec']), 's')
