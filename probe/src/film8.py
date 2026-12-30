"""film8.py: scenes with thin films (gaps 1e-2 to 1e-6) and their fitted meshes. Scene maker of r7acn/pub/att.py and mesher of r7acn/pub/mine.py, with the form taken out; the size at a film's end follows the GAP there (r7lad's finding), checked in FROZEN.md.
duo two flat faces; rr round on round; post narrow rigid post on a soft block; tee one block over two, three films meet; tri three rounds; wedge sharp corner on a face; edge round body over the end of a block; pass corner just past corner"""
import math, json, numpy as np
from scipy.spatial import cKDTree
from scene8 import Pose, area
import triangle as tr
ROOM = (8., 6.); MK = ()
class O: pass
class Shape:
    def __init__(s, P): s.poly = np.array(P, float)
class Rigid:
    def __init__(s, c, th=0.): s.c, s.th = np.array(c, float), float(th)
class Foot:
    def __init__(s, sh, mp, mu, **k): s.sh, s.mp, s.mu = sh, mp, mu; s.pose = dict(type='rigid', c=[float(v) for v in mp.c], th=mp.th)
    def world(s): return Pose(s.pose).fwd(s.sh.poly)[0]
def boxshape(a, b): h = a/2, b/2; return Shape([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]])
def grade(s0, s1, cs, hm, a=.35):
    """places from s0 to s1; spacing min(hm, h_c + a |s - c|) over centres (c, h_c)"""
    h = lambda s: min([hm]+[z+a*abs(s-c) for c, z in cs]); o = [s0]; br = sorted({s0, s1, *[c for c, _ in cs if s0 < c < s1]}); 
    for u, v in zip(br[:-1], br[1:]):
        t = [u]
        while t[-1] < v:
            d = h(t[-1]); d = min(d, h(min(v, t[-1]+d))); t.append(t[-1]+d)
        t = np.array(t); t = u+(t-u)*(v-u)/(t[-1]-u); t[-1] = v; o += list(t[1:])
    return np.array(o)
def inpt(P):                                       # a point inside a polygon (from its own triangulation)
    n = len(P); t = tr.triangulate(dict(vertices=P, segments=np.c_[np.arange(n), (np.arange(n)+1) % n]), 'p'); z = t['vertices'][t['triangles']]; a = abs(np.cross(z[:, 1]-z[:, 0], z[:, 2]-z[:, 0])) if False else abs((z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0])); return z[a.argmax()].mean(0)
def mesh(polys, films, crit, room, q=1., nl=2, hi=.45, lo=.12, a=.4):
    """films: list of (A, B) matched points; crit: (x, y, size). q scales every size"""
    cr = np.array(crit, float).reshape(-1, 3); K = cKDTree(np.concatenate([_cap(P, .02) for P in polys]))
    def size(x):
        x = np.atleast_2d(x); s = np.minimum(hi, lo+a*K.query(x)[0])*q
        return np.minimum(s, (q*cr[None, :, 2]+a*np.hypot(x[:, None, 0]-cr[None, :, 0], x[:, None, 1]-cr[None, :, 1])).min(1)) if len(cr) else s
    V = []; tab = {}
    def add(p):
        k = tuple(int(v) for v in np.floor(np.array(p)*2e10))
        for i in (0, -1, 1):
            for j in (0, -1, 1):
                z = tab.get((k[0]+i, k[1]+j))
                if z is not None: return z
        tab[k] = len(V); V.append((float(p[0]), float(p[1]))); return len(V)-1
    Fi = [([add(p) for p in A], [add(p) for p in B]) for A, B in films]; cov = {tuple(sorted(e)) for f in Fi for c in f for e in zip(c[:-1], c[1:])}; allf = np.array(sorted({i for f in Fi for c in f for i in c}), int); S = set(cov)
    for P in [np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float)]+list(polys):
        for u, v in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(v-u)); e = (v-u)/L; iu, iv = add(u), add(v); mid = []
            if len(allf): X = np.array(V)[allf]-u; t = X@e; d = abs(X[:, 0]*e[1]-X[:, 1]*e[0]); mid = [(t[k], allf[k]) for k in np.flatnonzero((d < 2e-10) & (t > 1e-10) & (t < L-1e-10))]
            r = [(0., iu)]+sorted(mid)+[(L, iv)]; ex = []
            for x, y, h in cr:                     # a node where a sharp point faces the side, outside films
                t = np.dot((x-u[0], y-u[1]), e); d = abs((x-u[0])*e[1]-(y-u[1])*e[0])
                if d < 30*h and 1e-10 < t < L-1e-10 and all(abs(t-m[0]) > .05*h for m in r+ex):
                    k = [m[0] > t for m in r].index(True)
                    if tuple(sorted((r[k-1][1], r[k][1]))) not in cov: ex.append((t, add(u+e*t)))
            r = sorted(r+ex)
            for (s, i), (t, j) in zip(r[:-1], r[1:]):
                if i == j: continue
                if tuple(sorted((i, j))) in cov: continue
                o = [s]
                while o[-1] < t: h = float(size(u+e*o[-1])[0]); h = min(h, float(size(u+e*min(t, o[-1]+h))[0])); o.append(o[-1]+h)
                o = np.array(o); o = s+(o-s)*(t-s)/(o[-1]-s); z = [i]+[add(u+e*w) for w in o[1:-1]]+[j]; S |= {tuple(sorted(w)) for w in zip(z[:-1], z[1:])}
    H = []; Cs = []
    for (A, B), (ia, ib) in zip(films, Fi):
        n = len(A); C = -np.ones((n, nl+1), int); C[:, 0] = ia; C[:, -1] = ib
        for k in (0, n-1):
            if ia[k] != ib[k]:
                for l in range(1, nl): C[k, l] = add(A[k]+(B[k]-A[k])*l/nl)
                S |= {tuple(sorted((C[k, l], C[k, l+1]))) for l in range(nl)}
        k = n//2; H.append((A[k-1]+A[k]+B[k-1]+B[k])/4); Cs.append(C)
    R = [[1e-3, 1e-3, 1, 0]]+[[*inpt(P), i+2, 0] for i, P in enumerate(polys)]
    d = dict(vertices=np.array(V), segments=np.array(sorted(S)), regions=np.array(R, float))
    if H: d['holes'] = np.array(H)
    nv = len(V); t = tr.triangulate(d, 'pq25AYYa%g' % (hi*q)**2)
    for _ in range(60):
        p, e = t['vertices'], t['triangles']; z = p[e]; ar = _ar(z)/2; w = .5*size(z.mean(1))**2; bad = ar > 1.1*w
        if not bad.any(): break
        n0 = len(e); u = dict(vertices=p, triangles=e, segments=t['segments'], triangle_attributes=t['triangle_attributes'], triangle_max_area=np.where(bad, np.maximum(w, ar/6), -1.)[:, None]); u |= {'holes': d['holes']} if H else {}; t = tr.triangulate(u, 'rpq25AYYa')
        if len(t['triangles']) == n0: break
    p, e = t['vertices'], t['triangles']; lab = np.round(t['triangle_attributes'][:, 0]).astype(int)-1; lab[lab < 0] = 0; assert abs(p[:nv]-np.array(V)).max() < 1e-13; X = [p]; E = [e]; Lb = [lab]; n = len(p)
    for (A, B), C in zip(films, Cs):
        for l in range(1, nl): m = np.flatnonzero(C[:, l] < 0); C[m, l] = n+np.arange(len(m)); n += len(m); X.append((A+(B-A)*l/nl)[m])
        q_ = [C[:-1, :-1], C[1:, :-1], C[:-1, 1:], C[1:, 1:]]; a_, b_, c_, d_ = [z.ravel() for z in q_]; T = np.r_[np.c_[a_, b_, d_], np.c_[a_, d_, c_]]; E.append(T); Lb.append(np.zeros(len(T), int))
    p, e, lab = np.concatenate(X), np.concatenate(E), np.concatenate(Lb); z = p[e]; s = _ar(z, 1); k = s != 0; e, lab, s = e[k], lab[k], s[k]; e[s < 0] = e[s < 0][:, [0, 2, 1]]; assert abs(abs(s).sum()/2/(room[0]*room[1])-1) < 1e-9, abs(s).sum()/2; return p, e, lab
def _ar(z, sg=0): v = (z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]); return v if sg else abs(v)
def _cap(P, m):
    o = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(1, int(np.ceil(np.hypot(*(b-a))/m))); o.append(a+(b-a)*np.arange(n)[:, None]/n)
    return np.concatenate(o)
def rot(p, a): c, s = math.cos(a), math.sin(a); return np.asarray(p)@np.array([[c, s], [-s, c]])
def rnd(R, g, tm=.35, Re=None): h = .1*math.sqrt(g*(Re or R)); t = grade(-tm, tm, [(0., h)], .05, .15); th = np.arcsin(t/R); n = int(np.ceil((2*np.pi-2*th[-1])/.07)); b = th[-1]+(2*np.pi-2*th[-1])*np.arange(1, n)/n; return t, np.r_[th, b]        # contact angle 0, places t, all angles
def build(t, q=1.):
    o = {}
    if t.split(':')[0] == 'post': return post(t, q)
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
    r.b = b; r.W = [z.world() for z in b]
    for z, P in zip(b, r.W):
        P_ = P; u, v = P_-np.roll(P_, 1, 0), np.roll(P_, -1, 0)-P_; an_ = abs(np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(1))); C(*[(*p, .012) for p in P_[an_ > .4]])
    return r
def post(t, q=1.):                                 # rigid post .3 wide on a block, through the pair of blocks (r7lad/pub/films.py)
    global boxshape
    _, g, mu, off = t.split(':'); off = float(off); bx = boxshape; boxshape = lambda A, B: bx(.3, 1.) if A == 1.2 else bx(A, B)
    try: r = build(f'duo:{g}:{mu}:1e6:{.13+off}', q)
    finally: boxshape = bx
    g = float(g); x0, x1 = 4.23+off-.15, 4.23+off+.15; e = .3*g*q; x = grade(x0, x1, [(x0, e), (x1, e)], .1*q); r.films = [(np.c_[x, 0*x+2.9], np.c_[x, 0*x+2.9+g])]; r.crit = [(*z, .3*g) for y in (2.9, 2.9+g) for z in ((x0, y), (x1, y))]+[(*p, .012) for P in r.W for p in P]; r.pair = [(0, 1, (4.23+off, 2.9), 0.)]; A, B = r.films[0]; c = A[:, 0]-A[0, 0]; at = lambda z: abs(c-z).argmin(); i, j = at(.25*c[-1]), at(.75*c[-1]); r.cols = [((A[i], B[i]), (A[j], B[j]), c[j]-c[i])]; r.name = t; return r
def draw(r, kinds=('duo', 'rr', 'post', 'tee', 'edge', 'wedge', 'pass', 'tri')):   # one film scene from the generator r (gap 1e-1.3 to 1e-5; the ranges of r7sld's draw)
    g = '%.3g' % 10**r.uniform(-5, -1.3); m = lambda: '1e6' if r.random() < .35 else '%.3g' % 10**r.uniform(1.5, 4.5); u = lambda a, b: '%.3g' % r.uniform(a, b); k = str(r.choice(kinds)); a = dict(duo=lambda: [m(), m(), u(-.6, .6)], rr=lambda: [m(), m(), u(-1.2, 1.2)], post=lambda: ['%.3g' % 10**r.uniform(1.5, 4.5), u(-.6, .4)], tee=lambda: [m(), m(), m(), '%.3g' % (float(g)*10**r.uniform(-.5, .5))], edge=lambda: [m(), m(), u(-.1, .1)], wedge=lambda: [m(), m(), u(-.25, .25)], tri=lambda: [m(), m(), m()])
    a['pass'] = lambda: [m(), m(), '%.3g' % (r.choice([-1, 1])*10**r.uniform(-4, -1))]; return ':'.join([k, g]+a[k]())
def make(name, t):
    from gen8 import basic, scene, g_
    r = build(t); b = [dict(outline=P.tolist(), rest=z.sh.poly.tolist(), pose=z.pose, stiff='rigid' if z.mu >= 1e6 else z.mu, rho=0., K=None) for z, P in zip(r.b, r.W)]; L = basic(b); cr = []; fi = {(0, 1): 0, (1, 2): 1, (0, 2): 2} if t[:3] == 'tri' else {(0, 2): 0, (1, 2): 1, (0, 1): 2} if t[:3] == 'tee' else {}
    for i, j, c, ph in r.pair:                     # push together, slide past, roll: opposite loads on two neighbours, about the film's place
        s = '' if len(r.pair) == 1 else '%d%d' % (i, j)
        for n, v in (('press', (0, 1, 0)), ('slide', (1, 0, 0)), ('roll', (0, 0, 1))):
            v = (*rot(v[:2], ph), v[2]); ps = []
            for k, sg in ((i, -1), (j, 1)): A, m, J = area(r.W[k]); fx, fy, M = [sg*float(z) for z in v]; M = M-((m[0]-c[0])*fy-(m[1]-c[1])*fx); ps.append(dict(body=k, f=['%s-%s*(y-%s)' % (g_(fx/A), g_(M/J), g_(m[1])), '%s+%s*(x-%s)' % (g_(fy/A), g_(M/J), g_(m[0]))]))
            L.append(dict(name=n+s, parts=ps, mix=False))
        if fi.get((i, j), 0) >= len(r.cols): continue
        a, b_, w = r.cols[fi.get((i, j), 0)]; cr.append(dict(load='press'+s, lines=[[np.array(z).tolist() for z in a], [np.array(z).tolist() for z in b_]], way=float(w), true=None))
    return scene(name, 'film', b, L, film=t, gap=float(t.split(':')[1]), cross=cr)
def tris(S, q): r = build(S.d['film'], q); r0 = build(S.d['film']); p, e, lab = mesh([b.outline for b in S.bodies], r.films, r0.crit, ROOM, q, 2); return p, e, lab-1
