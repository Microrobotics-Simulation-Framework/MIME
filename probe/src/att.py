"""Scenes, loads and comparison: the frozen form (foot.py, con.solve, unchanged) against mine.Ref.  python -W ignore att.py OUT key=val,... scene ...
duo:g:m1:m2:s        two blocks of unequal size and stiffness, flat faces, shift s
rr:g:m1:m2:phi       round (.8) on round (.5), contact direction phi from vertical
wedge:g:m1:m2:th     sharp corner (40 degrees), leaning by th, on the face of a block
tee:g:m1:m2:m3:g2    one block over two, slit g2 between the lower two: three films meet
tri:g:m1:m2:m3       three rounds, each almost touching the other two: a pore shut in
wave:g:m1:m2:A       wavy face (2 waves, height A) on a flat one: a pocket shut in
lean:g:m1:m2:th      flat faces at an angle th
pass:g:m1:m2:s       corner past corner, overlap length s (may be < 0)
edge:g:m1:m2:s       round body over a block, its lowest point a way s inside the block's edge (< 0: past it)
cup:g:m1             hollow cup on the floor, rims at g; also a pump in the water inside"""
import sys, json, time, math
from foot import *
from core import Shape, Rigid, boxshape, mpts, loads
from con import solve, mixt, dp
import mine
from mine import grade, Ref
MK = (.2, .04, .008, .0016, .00032, 6.4e-5, 1.28e-5, 2.56e-6); ROOM = (8., 6.)
class O: pass
def rot(p, a): c, s = math.cos(a), math.sin(a); return np.asarray(p)@np.array([[c, s], [-s, c]])
def rnd(R, g, tm=.35, Re=None): h = .1*math.sqrt(g*(Re or R)); t = grade(-tm, tm, [(0., h)], .05, .15); th = np.arcsin(t/R); n = int(np.ceil((2*np.pi-2*th[-1])/.07)); b = th[-1]+(2*np.pi-2*th[-1])*np.arange(1, n)/n; return t, np.r_[th, b]        # contact angle 0, places t, all angles
def build(t, o, q=1.):
    f = float(o.get('f', 1)); mk = tuple(float(z) for z in o['marks'].split('/') if z != 'none') if 'marks' in o else MK; k, *a = t.split(':'); a = [float(z) for z in a]; g = a[0]; r = O(); r.name = t; r.g = g; r.films = []; r.crit = []; r.water = None
    kw = dict(hb=.5*f, w=1., fine=4, loc=f, part=2.); body = lambda P, c, mu, th=0.: Foot(Shape(P), Rigid(c, th), mu, **kw); box = lambda a_, b_, c, mu, th=0.: Foot(boxshape(a_, b_), Rigid(c, th), mu, **kw); C = lambda *p: [r.crit.append(z) for z in p]
    def flat(x0, x1, lo, hi, e0, e1, hm=.15):      # film between functions lo, hi; e0, e1: size at the ends
        x = grade(x0, x1, [(x0, q*e0), (x1, q*e1)], hm*q); A, B = np.c_[x, [lo(z) for z in x]], np.c_[x, [hi(z) for z in x]]; r.films.append((A, B)); C((*A[0], e0), (*B[0], e0), (*A[-1], e1), (*B[-1], e1))
    if k == 'duo':
        m1, m2, s = a[1:]; b = [box(1.6, 1.2, (4.1, 2.9-.6), m1), box(1.2, 1., (4.1+s, 2.9+g+.5), m2)]; x0, x1 = max(3.3, 3.5+s), min(4.9, 4.7+s); flat(x0, x1, lambda x: 2.9, lambda x: 2.9+g, .3*g, .3*g); r.pair = [(0, 1, ((x0+x1)/2, 2.9), 0.)]
    elif k == 'rr':
        m1, m2, ph = a[1:]; R1, R2 = .8, .5; T, th1 = rnd(R1, g, Re=.31); th2 = np.arcsin(T/R2); n = 70; be = th2[-1]+(2*np.pi-2*th2[-1])*np.arange(1, n)/n; th2 = np.r_[th2, be]; P1 = np.c_[R1*np.sin(th1), R1*np.cos(th1)]; P2 = np.c_[R2*np.sin(th2), -R2*np.cos(th2)]; c0 = np.array([4.1, 2.6]); d = rot([0, 1.], -ph)
        P1, P2 = rot(P1, -ph), rot(P2, -ph); c2 = c0+d*(R1+R2+g); b = [body(P1[::-1], c0, m1), body(P2, c2, m2)]; r.films = [(P1[:len(T)]+c0, P2[:len(T)]+c2)]; ge = np.hypot(*(r.films[0][0][0]-r.films[0][1][0])); C(*[(*F[i], .3*ge) for F in r.films[0] for i in (0, -1)]); r.pair = [(0, 1, c0+d*R1, -ph)]
    elif k == 'wedge':
        m1, m2, th = a[1:]; h = math.radians(20); L = 1.3; P = np.array([[0, 0], [L*math.sin(h), L*math.cos(h)], [-L*math.sin(h), L*math.cos(h)]]); cen = P.mean(0); b = [box(1.7, 1.2, (4.15, 1.5), m1), Foot(Shape(P-cen), Rigid(np.array([4.02, 2.1+g])+rot(cen, th), th), m2, **kw)]; C((4.02, 2.1, .25*g), (4.02, 2.1+g, .25*g)); r.pair = [(0, 1, (4.02, 2.1), 0.)]; r.jp = [((4.02, 2.1), (4.02, 2.1+g))]
    elif k == 'tee':
        m1, m2, m3, g2 = a[1:]; x = 4.05; y = 2.4; b = [box(1.1, 1.2, (x-g2/2-.55, y-.6), m1), box(1.3, 1.2, (x+g2/2+.65, y-.6), m2), box(1.5, 1., (x+.15, y+g+.5), m3)]; e = .3*min(g, g2); flat(x-.6, x-g2/2, lambda z: y, lambda z: y+g, .3*g, e); flat(x+g2/2, x+.9, lambda z: y, lambda z: y+g, e, .3*g); s = grade(y-1.2, y, [(y-1.2, .3*q*g2), (y, q*e)], .15*q); r.films.append((np.c_[0*s+x-g2/2, s], np.c_[0*s+x+g2/2, s])); C((x-g2/2, y-1.2, .3*g2), (x+g2/2, y-1.2, .3*g2)); r.pair = [(0, 2, (x-.3, y), 0.), (1, 2, (x+.45, y), 0.), (0, 1, (x, y-.6), -np.pi/2)]
    elif k == 'tri':
        ms = a[1:4]; R = .6; D = 2*R+g; ce = np.array([[3.5, 2.2], [3.5+D, 2.2], [3.5+D/2, 2.2+D*math.sqrt(.75)]]); T, _ = rnd(R, g, .2, R/2); T = T[abs(T) <= .2]; w = np.arcsin(T/R); an = lambda i, j: math.atan2(*(ce[j]-ce[i])[::-1]); b = []; Ps = []; I = {}
        for i in range(3):
            j, l = [z for z in range(3) if z != i]; al, be = sorted([(an(i, j), j), (an(i, l), l)], key=lambda z: z[0]); 
            if (be[0]-al[0]) > np.pi: al, be = be, (al[0]+2*np.pi, al[1])
            gp = lambda u, v: u+(v-u)*np.arange(1, int(np.ceil((v-u)/.07)))/int(np.ceil((v-u)/.07)); A = np.r_[al[0]+w, gp(al[0]+w[-1], be[0]+w[0]), be[0]+w, gp(be[0]+w[-1], al[0]+w[0]+2*np.pi)]; P = R*np.c_[np.cos(A), np.sin(A)]; Ps.append(P); n0 = len(w); n1 = n0+len(gp(al[0]+w[-1], be[0]+w[0])); I[i, al[1]] = P[:n0]+ce[i]; I[i, be[1]] = P[n1:n1+n0]+ce[i]; b.append(body(P, ce[i], ms[i]))
        for i, j in ((0, 1), (1, 2), (0, 2)): F = (I[i, j], I[j, i][::-1]); r.films.append(F); ge = np.hypot(*(F[0][0]-F[1][0])); C(*[(*z[l], .3*ge) for z in F for l in (0, -1)])
        r.pair = [(i, j, (ce[i]+ce[j])/2, an(i, j)-np.pi/2) for i, j in ((0, 1), (1, 2), (0, 2))]
    elif k == 'wave':
        m1, m2, A = a[1:]; W = 1.4; y = 2.5; fn = lambda x: A*(1-np.cos(4*np.pi*x/W))/2; Re = 1/(A/2*(4*np.pi/W)**2); x = grade(-W/2+.0, W/2, [(z, .15*math.sqrt(g*Re)) for z in (-W/2, 0., W/2)], .025, .12); xs = W/4; x2 = x; low = lambda z: y+g+fn(z); P = np.r_[np.c_[x, fn(x)], [[W/2, 1.], [-W/2, 1.]]]; b = [box(1.9, 1.2, (4.05, y-.6), m1), body(P-[0, .5], (4., y+g+.5), m2)]; r.films = [(np.c_[x+4., 0*x+y], np.c_[x+4., y+g+fn(x)])]; C(*[(*F[i], .3*g) for F in r.films[0] for i in (0, -1)]); r.pair = [(0, 1, (4., y), 0.)]
    elif k == 'lean':
        m1, m2, th = a[1:]; y = 2.4; cn = rot([-.7, -.5], th); c = np.array([3.4, y+g])-cn; x1 = 3.4+1.4*math.cos(th); b = [box(1.9, 1.2, (4.15, y-.6), m1), box(1.4, 1., c, m2, th)]; ge = g+(x1-3.4)*math.tan(th); flat(3.4, x1, lambda x: y, lambda x: y+g+(x-3.4)*math.tan(th), .3*g, .3*min(ge, .5)); r.pair = [(0, 1, (3.4, y), 0.)]
    elif k == 'pass':
        m1, m2, s = a[1:]; y = 2.8; b = [box(1.5, 1.2, (4.-.75, y-.6), m1), box(1.3, 1., (4.-s+.65, y+g+.5), m2)]; e = .3*math.hypot(g, min(s, 0.))
        if s > 1e-9: flat(4.-s, 4., lambda x: y, lambda x: y+g, min(e, .25*s), min(e, .25*s))
        else: C((4., y, e), (4.-s, y+g, e))
        r.pair = [(0, 1, (4.-s/2, y), 0.)]; r.jp = [((4.-max(s, 0)/2, y), (4.-s+max(s, 0)/2, y+g))]
    elif k == 'edge':
        m1, m2, s = a[1:]; R = .7; y = 2.4; T, th = rnd(R, g); xe = 4.; xc = xe-s; P = np.c_[R*np.sin(th), -R*np.cos(th)]; T2 = R*np.sin(th[:len(T)]); hh = lambda x: y+g+R-math.sqrt(R*R-(x-xc)**2); b = [box(1.6, 1.2, (xe-.8, y-.6), m1)]; x0 = xc+T2[0]
        ge = hh(xe)-y; X = grade(x0, xe, ([(xc, .1*math.sqrt(g*R))] if x0 < xc < xe else [])+[(xe, .3*ge)], .05, .15); X[0] = x0
        V = np.c_[X-xc, [hh(z)-(y+g+R) for z in X]]; e_ = math.asin(min(1, max(-1, (xe-xc)/R))); ot = P[(th > e_+min(.05, .3*ge/R)) & (th < 2*np.pi-math.asin(.35/R)-.01)]; P = np.r_[V, ot]; b.append(body(P, (xc, y+g+R), m2)); B = np.c_[X, y+g+R+V[:, 1]]; A = np.c_[X, 0*X+y]; r.films = [(A, B)]; C(*[(*F[i], .3*(B-A)[i, 1]) for F in (A, B) for i in (0, -1)]); r.pair = [(0, 1, (xe-max(s, 0.), y), 0.)]; r.jp = [((min(xc, xe), y), (min(xc, xe), hh(min(xc, xe))))]
    elif k == 'dfl':                               # round body on the floor
        m1 = a[1]; R = .8; T, th = rnd(R, g); P = np.c_[R*np.sin(th), -R*np.cos(th)]; c = np.array([4.2, R+g]); b = [body(P, c, m1)]; B = np.c_[4.2+T, g+R*(1-np.cos(th[:len(T)]))]; P0 = P.copy(); P0[:, 1] = -R*np.cos(th); r.films = [(np.c_[4.2+T, 0*T], P[:len(T)]+c)]; C(*[(*F[i], .3*B[i, 1]) for F in r.films[0] for i in (0, -1)]); r.pair = [(0, None, (4.2, 0.), 0.)]
    elif k == 'cup':
        m1 = a[1]; w, W, H, h = .3, 1.8, 1.2, .8; P = np.array([[-W/2, 0], [-W/2+w, 0], [-W/2+w, h], [W/2-w, h], [W/2-w, 0], [W/2, 0], [W/2, H], [-W/2, H]]); b = [Foot(Shape(P-[0, .6]), Rigid((4.1, g+.6), 0.), m1, **kw)]
        for x0 in (4.1-W/2, 4.1+W/2-w): flat(x0, x0+w, lambda x: 0., lambda x: g, .3*g, .3*g)
        r.pair = [(0, None, (4.1, 0.), 0.)]; r.water = lambda x: np.c_[np.exp(-((x[:, 0]-4.25)**2+(x[:, 1]-.4-g)**2)/.02), 0*x[:, 0]]
    if k not in ('wedge', 'pass', 'edge'): r.jp = [(F[0][i], F[1][i]) for F in r.films for i in [np.hypot(*(F[1]-F[0]).T).argmin() if k in ('rr', 'tri', 'dfl') else len(F[0])//2]]
    if k == 'wave': i = abs(r.films[0][0][:, 0]-4.).argmin(); j = abs(r.films[0][0][:, 0]-4.35).argmin(); r.jp = [(r.films[0][0][z], r.films[0][1][z]) for z in (i, j)]
    if k == 'lean': i = abs(r.films[0][0][:, 0]-3.4-g/max(a[3], 1e-9)).argmin(); r.jp = [(r.films[0][0][i], r.films[0][1][i])]
    r.cols = []                                    # two cross lines a film: the change of flow between them is the volume the faces squeeze out
    for A, B in r.films:
        G = np.hypot(*(B-A).T); c = np.r_[0, np.cumsum(np.hypot(*np.diff(A, axis=0).T))]; at = lambda z: abs(c-z).argmin()
        if k in ('rr', 'tri', 'wave', 'edge', 'dfl'): i = G.argmin() if k != 'wave' else abs(A[:, 0]-4.).argmin(); w = 1.2*math.sqrt(g*(1/(a[3]/2*(4*np.pi/1.4)**2) if k == 'wave' else .4)); i, j = at(max(0, c[i]-w)), at(min(c[-1], c[i]+w))
        elif k == 'lean': i, j = at(.5*g/max(a[3], 1e-9)), at(min(.9*c[-1], 2*g/max(a[3], 1e-9)))
        else: i, j = at(.25*c[-1]), at(.75*c[-1])
        r.cols.append(((A[i], B[i]), (A[j], B[j]), c[j]-c[i]))
    r.sc = FScene(b, room=ROOM, h=f, pose=(), marks=mk); r.b = b; r.W = [z.world() for z in b]
    for z, P in zip(b, r.W):
        P_ = P; u, v = P_-np.roll(P_, 1, 0), np.roll(P_, -1, 0)-P_; an_ = abs(np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(1))); C(*[(*p, .012) for p in P_[an_ > .4]])
    return r
def msh(r, t, o, q, nl):                           # the film columns follow q, outlines do not
    z = build(t, o, q); return mine.mesh([P for P in r.W], z.films, z.crit, ROOM, q, nl)
def lds(r):
    b = r.b; o = [l for i, z in enumerate(b) for l in loads(z, i, z.mu < 1e5)]; r.names = [f'{i}{n}' for i, z in enumerate(b) for n in ('x', 'y', 't', 's', 'b')[:5 if z.mu < 1e5 else 3]]; r.ns = len(o); r.multi = []
    def wr(i, c0, fx, fy, m):
        P = r.W[i]; Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; c = ((P+Q)*k[:, None]).sum(0)/(6*A); p, q = P-c, Q-c; k = p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0]; J = (k*((p*p).sum(1)+(p*q).sum(1)+(q*q).sum(1))).sum()/12; m = m-((c[0]-c0[0])*fy-(c[1]-c0[1])*fx); return (i, lambda x: np.stack([fx/A-m/J*(x[:, 1]-c[1]), fy/A+m/J*(x[:, 0]-c[0])], 1))
    for i, j, c, ph in r.pair:                     # ph turns 'up' into the direction from i to j
        s = '' if len(r.pair) == 1 else '%d%d' % (i, j)
        for n, v in (('press', (0, 1, 0)), ('slide', (1, 0, 0)), ('roll', (0, 0, 1))): v = (*rot(v[:2], ph), v[2]); m = [wr(i, c, *[-z for z in v])]+([wr(j, c, *v)] if j is not None else []); r.names.append(n+s); r.multi.append((len(o), len(m))); o += m
    if r.water: r.names.append('pump'); r.multi.append((len(o), 1)); o.append((-1, r.water))
    r.T = np.zeros((len(o), len(r.names))); r.T[:r.ns, :r.ns] = np.eye(r.ns)
    for l, (a, n) in enumerate(r.multi): r.T[a:a+n, r.ns+l] = 1
    r.jn = [len(o)]; return o
def jumps(r, v0, v1):                              # normal and along-face difference of speeds across the film, (films, 2, loads)
    out = []
    for (a, b), u, w in zip(r.jp, v0, v1): n = np.subtract(b, a); n = n/np.hypot(*n); t = np.array([n[1], -n[0]]); d = w-u; out.append([n@d, t@d])
    return np.array(out)
class Tr: pass
def truth(r, t, o, L, q, k):
    M = msh(r, t, o, q, 2); R = Ref(M, [z.mu for z in r.b], L, k); s = Tr(); T = r.T; s.P = T.T@R.P@T; s.nt = R.nt; s.bad = R.bad; s.last = R.last; a, b = [np.array([z[c] for z in r.jp], float) for c in (0, 1)]; V = [R.at(a+(b-a)*z)@T for z in (.001, .5, .999)]; s.J = jumps(r, extr(V[0], V[2], V[1], 0), extr(V[0], V[2], V[1], 1)); s.flux = leak(r, lambda x: R.at(x)@T); s.C = close_(r, lambda x: R.at(x)@T); return s
def close_(r, vel):                               # mean closing speed of each film between its two cross lines
    o = []
    for p, q, l in r.cols: f = leak(r, vel, [p, q])[:, 0]; o.append((f[1]-f[0])/l)
    return np.array(o)
def leak(r, vel, jp=None):                                  # flow through each film at its place, and the part beyond what the two faces carry
    x, w = np.polynomial.legendre.leggauss(6); o = []
    for a, b in jp or r.jp: a, b = np.array(a), np.array(b); g = np.hypot(*(b-a)); n = (b-a)/g; t = np.array([n[1], -n[0]]); u = np.einsum('qdl,d->ql', vel(a+(b-a)*np.r_[.001, (x+1)/2, .999][:, None]), t); tot = g*(w/2)@u[1:-1]; o.append([tot, tot-g*(u[0]+u[-1])/2])
    return np.array(o)
from scipy.spatial import cKDTree
def form(r, t, o, L, q, nl, ng, delta=1e-12):
    M = msh(r, t, o, q, nl); x, w, lab = mpts(M, ng); c0 = r.sc.pair if hasattr(r.sc, 'pair') else None
    z = O(); z.sc = r.sc; z.ns = len(L); z.multi = []; u = solve(z, x, w, lab, L, delta); T = r.T; s = Tr(); s.P = T.T@u.P@T; s.Pc = None if u.Pc is None else T.T@u.Pc@T; s.n = u.n; s.pts = len(x); s.c = u.c@T; s.small = u.small
    def vel(y, lab=None): G = r.sc.rows(y, np.zeros(len(y), int) if lab is None else lab); return np.stack([G[1]@s.c, -(G[0]@s.c)], 1)
    ab = np.array([p for ab_ in r.jp for p in ab_]); lb = lambda m: np.array([z_ for _ in r.jp for z_ in m]); 
    v = vel(ab[::2]+1e-3*(ab[1::2]-ab[::2])), vel(ab[1::2]-1e-3*(ab[1::2]-ab[::2])); m = np.array([vel((a+b)[None]/2)[0] for a, b in zip(ab[::2], ab[1::2])])
    s.J = jumps(r, extr(*v, m, 0), extr(*v, m, 1)); s.flux = leak(r, vel); s.C = close_(r, vel); return s
def extr(v0, v1, vm, k):                           # faces from .001, .5, .999 by the parabola
    x = np.array([.001, .5, .999]); y = float(k); w = [np.prod([(y-x[j])/(x[i]-x[j]) for j in range(3) if j != i]) for i in range(3)]; return w[0]*v0+w[1]*vm+w[2]*v1
def run(t, o):
    t0 = time.time(); r = build(t, o); L = lds(r); hs = [float(z) for z in o.get('q', '1.5/1').split('/')]; A = [truth(r, t, o, L, q, 3) for q in hs]; R = A[-1]; t1 = time.time(); d = dict(task=t, set=o, names=r.names, ns=r.ns, T=np.diag(R.P).tolist(), own=dp(A[0].P, R.P).round(3).tolist(), ownm=mixt(A[0].P, R.P, r.ns), bad=R.bad, last=R.last, tri=R.nt, JT=R.J.tolist(), J0=A[0].J.tolist(), CT=R.C.tolist(), C0=A[0].C.tolist(), QT=R.flux.tolist(), Q0=A[0].flux.tolist())
    if not int(o.get('ref', 0)):
        s = form(r, t, o, L, float(o.get('qp', 1.2)), int(o.get('nl', 1)), int(o.get('ng', 5)), float(o.get('delta', 1e-12))); d |= dict(err=dp(s.P, R.P).round(3).tolist(), mix=mixt(s.P, R.P, r.ns), chol=None if s.Pc is None else dp(s.Pc, R.P).round(2).tolist(), n=s.n, pts=s.pts, J=s.J.tolist(), C=s.C.tolist(), Q=s.flux.tolist())
    d['sec'] = [round(t1-t0), round(time.time()-t1)]; return d
def show(d):
    m = lambda v: max(v, key=abs); n = d['names']; i = lambda e: max(range(len(e)), key=lambda j: abs(e[j])); T = np.array(d['JT']); r_ = lambda k: (np.array(d[k])/T-1)*100; ns = d['ns']; ix = [ns+3*l+j for l in range((len(n)-ns)//3) for j in range(3)]
    s = '%-34s own %.2f %s bad %.0e/%.0e tri %d' % (d['task'], m(d['own']), d['ownm'], d['bad'], d['last'], d['tri'])
    if 'err' in d: k = i(d['err']); s += ' | worst %s %.2f mix %s | ' % (n[k], d['err'][k], d['mix'])+' '.join('%s %.1f' % (n[j], d['err'][j]) for j in range(ns, len(n)))+' | usual %.1f n%d pts%d' % (m(d['chol']) if d['chol'] else 0, d['n'], d['pts'])
    pc = lambda a, b: 100*(np.array(a)-np.array(b))/abs(np.array(b)); nn = range(ns, len(n)); Z = np.array(d['CT']); E0 = pc(d['C0'], Z) if len(Z) else 0; E = pc(d['C'], Z) if 'C' in d and len(Z) else 0*Z; S = pc(d['J'], d['JT'])[:, 1] if 'J' in d else 0*T[:, 1]; S0 = pc(d['J0'], d['JT'])[:, 1]
    s += '\n    squeeze speed % (truth own): '+' ; '.join('film%d ' % f+' '.join('%s %.0f(%.1f)' % (n[j], E[f, j], E0[f, j]) for j in nn if 'press' in n[j] or 'pump' in n[j]) for f in range(len(Z)))+' | slip speed %: '+' ; '.join('film%d ' % f+' '.join('%s %.0f(%.1f)' % (n[j], S[f, j], S0[f, j]) for j in nn if 'slide' in n[j]) for f in range(len(S)))
    if 'Q' in d: Q, R, Z = [np.array(d[k]) for k in ('Q', 'QT', 'Q0')]; s += '\n    flow %, beyond the faces %: '+' ; '.join('film%d ' % f+' '.join('%s %.0f %.0f(%.0f)' % (n[j], *(100*(Q-R)[f, :, j]/abs(R[f, :, j])), 100*(Z-R)[f, 1, j]/abs(R[f, 1, j])) for j in range(ns, len(n))) for f in range(len(T)))
    print(s, d['sec'], flush=True)
if __name__ == '__main__':
    out = open(sys.argv[1], 'a'); o = dict(z.split('=') for z in sys.argv[2].split(',') if z)
    for t in sys.argv[3:]:
        try: d = run(t, o); show(d)
        except Exception as e:
            import traceback; traceback.print_exc(); d = dict(task=t, set=o, fail=repr(e)[:200]); print(t, 'FAIL', flush=True)
        out.write(json.dumps(d)+'\n'); out.flush()
