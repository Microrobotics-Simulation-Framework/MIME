"""Scenes: faces (straight or round), regions with a material. Lengths in cells of size 1. Room side = region -1 (rigid, at rest)."""
import math, numpy as np
class Scene:
    def __init__(s): s.P = []; s.F = []; s.R = {}                     # points; faces (kind, i, j, left, right, arc, tag); regions
    def pt(s, p):
        for k, q in enumerate(s.P):
            if math.hypot(q[0]-p[0], q[1]-p[1]) < 1e-12: return k
        s.P.append((float(p[0]), float(p[1]))); return len(s.P)-1
    def seg(s, p, q, left, right, tag=0): s.F.append(('L', s.pt(p), s.pt(q), left, right, None, tag))
    def poly(s, V, inside, outside, tag=0):
        for p, q in zip(V, V[1:]+V[:1]): s.seg(p, q, inside, outside, tag)
    def disc(s, c, r, inside, outside, n=4, tag=0, t0=.1):
        t = t0+2*math.pi*np.arange(n+1)/n; X = [(c[0]+r*math.cos(a), c[1]+r*math.sin(a)) for a in t[:-1]]; X.append(X[0])
        for k in range(n): s.F.append(('A', s.pt(X[k]), s.pt(X[k+1]), inside, outside, (c[0], c[1], r, t[k], t[k+1]), tag))
    def region(s, k, kind, at, mu=1., K=None, al=0., f=(0., 0.), p=0., F=(0., 0., 0.), c=None, net=False, pf=None, n=1., held=False): s.R[k] = dict(kind=kind, at=at, mu=mu, K=K, al=al, f=f, p=p, F=F, c=c, net=net, pf=pf, n=n, held=held)
def xy(s, f, u):
    k, i, j, _, _, a, _ = f; u = np.asarray(u, float)
    if k == 'L': p, q = np.array(s.P[i]), np.array(s.P[j]); return p+(q-p)*u[..., None]
    t = a[3]+(a[4]-a[3])*u; return np.stack([a[0]+a[2]*np.cos(t), a[1]+a[2]*np.sin(t)], -1)
def length(s, f): return math.dist(s.P[f[1]], s.P[f[2]]) if f[0] == 'L' else f[5][2]*abs(f[5][4]-f[5][3])
def dist(s, f, X):
    if f[0] == 'L': p, q = np.array(s.P[f[1]]), np.array(s.P[f[2]]); e = q-p; t = np.clip(((X-p)@e)/(e@e), 0, 1); return np.hypot(*(X-p-t[:, None]*e).T)
    a = f[5]; d = X-np.array(a[:2]); r = np.hypot(*d.T); m = (a[3]+a[4])/2; t = m+(np.arctan2(d[:, 1], d[:, 0])-m+np.pi) % (2*np.pi)-np.pi; q = np.clip(t, a[3], a[4]); return np.hypot(d[:, 0]-a[2]*np.cos(q), d[:, 1]-a[2]*np.sin(q))
def feature(s, f, X):
    """distance to the nearest face that shares no point with f"""
    o = [g for g in s.F if g is not f and not {g[1], g[2]} & {f[1], f[2]}]; return np.min([dist(s, g, X) for g in o], 0) if o else np.full(len(X), 1e9)
def wet(s, k): return s.R[k]['kind'] != 'rigid' if k in s.R else False
L_room = [(0., 0.), (9., 0.), (9., 6.), (4.2, 6.), (4.2, 2.6), (0., 2.6)]
BOX = [(0., 0.), (9., 0.), (9., 6.), (0., 6.)]
def rect(c, a, b, th=0.):
    C, S = math.cos(th), math.sin(th); return [(c[0]+C*x-S*y, c[1]+S*x+C*y) for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]
def tilt(V, th=.17, o=(4.5, 3.)):
    C, S = math.cos(th), math.sin(th); return [(o[0]+C*(x-o[0])-S*(y-o[1]), o[1]+S*(x-o[0])+C*(y-o[1])) for x, y in V]
def make(name):
    """names: sheet_T_GAP_MU_LOAD ; shrink_ROOM_R_GAP ; box_GAP_MOTION ; stack_GAP ; soft_GAP_MU ; por_K ; three ; thin (shear dependent)"""
    s = Scene(); a = name.split('_'); k = a[0]; T = lambda V: tilt(V); T1 = lambda p: tilt([p])[0]; room = BOX
    if k == 'shrink' and a[1] == 'in': room = L_room
    s.poly(T(room), 0, -1); s.region(0, 'keep', T1((8.7, .3)))
    if k == 'sheet':
        t, g, mu = float(a[1]), a[2], float(a[3]); y = 3.1 if g == 'f' else float(g)+t/2; s.poly(T(rect((4.3, y), 1.5, t/2)), 1, 0)
        s.region(1, 'swell', T1((4.3, y)), mu=mu, K=1.*mu if a[4] != 'keep' else None, p=1. if a[4] == 'pin' else 0., pf=(lambda X: np.cos(2.1*X[:, 0]+.4)) if a[4] in ('pvar',) else None, f=(1., .3) if a[4] in ('push', 'keep') else (0., 0.))
        if a[4] == 'keep': s.R[1]['kind'] = 'keep'
    if k == 'stack':
        t = .05; g = float(a[1]); s.poly(T(rect((4.3, g+t/2), 1.5, t/2)), 1, 0); s.poly(T(rect((4.3, 2*g+1.5*t), 1.5, t/2)), 2, 0)
        s.region(1, 'swell', T1((4.3, g+t/2)), mu=30., K=30., p=1.); s.region(2, 'swell', T1((4.3, 2*g+1.5*t)), mu=30., K=30., f=(1., -1.))
    if k == 'shrink':
        r, g = float(a[2]), float(a[3]); c = {'in': (4.2+(r+g)/math.sqrt(2)*1., 2.6-(r+g)/math.sqrt(2)), 'cor': (r+g, r+g), 'flat': (3.1, r+g)}[a[1]]; b = (7., 3.7) if a[1] != 'in' else (1.7, 1.3)
        s.disc(T1(c), r, 1, 0); s.disc(T1(b), .8, 2, 0, t0=.33); s.region(1, 'swell', T1(c), mu=1., K=1., p=-1., net=True); s.region(2, 'swell', T1(b), mu=1., K=1., net=True)
    if k == 'box':
        g = float(a[1]); V = rect((4.3, g+.6), .9, .6); s.poly(T(V), 1, 0); s.region(1, 'rigid', T1((4.3, g+.6)), c=T1((4.3, g+.6)), F=dict(push=(1., .2, 0.), fall=(0., -1., 0.), spin=(0., 0., 1.))[a[2]])
    if k == 'soft':
        g = float(a[1]); c = T1((4.3, g+.9)); s.disc(c, .9, 1, 0); s.region(1, 'keep', c, mu=float(a[2]), f=(.3, -1.))
    if k == 'por':
        V = T(rect((4.3, 3.), 1.3, .8)); s.poly(V, 1, 0); s.region(1, 'keep', T1((4.3, 3.)), mu=1., al=1/float(a[1])); s.R[0]['pf'] = None; s.disc(T1((1.6, 3.4)), .5, 2, 0); s.region(2, 'rigid', T1((1.6, 3.4)), c=T1((1.6, 3.4)), F=(1., .4, 0.))
    if k == 'three':                                                       # gas and stiff keeping solid share a face; both touch the fluid: two meeting points
        g = float(a[1]); y0, y1 = g, g+.9; A, B, C, D, E, F = [T1(p) for p in ((3., y0), (4.2, y0), (5.6, y0), (5.6, y1), (4.2, y1), (3., y1))]
        s.seg(A, B, 1, 0); s.seg(B, E, 1, 2); s.seg(E, F, 1, 0); s.seg(F, A, 1, 0); s.seg(B, C, 2, 0); s.seg(C, D, 2, 0); s.seg(D, E, 2, 0)
        s.region(1, 'swell', T1((3.6, g+.45)), mu=.05, K=1., f=(.5, -1.), p=1.); s.region(2, 'keep' if a[2] != 'r' else 'rigid', T1((4.9, g+.45)), mu=100., f=(0., .7), c=T1((4.9, g+.45)))
    if k == 'thin':
        c = T1((4.3, float(a[1])+.8)); s.disc(c, .8, 1, 0); s.region(1, 'rigid', c, c=c, F=(1., -.5, 0.)); s.R[0]['n'] = float(a[2])
    w = [q for q in s.R.values() if q['kind'] == 'swell']
    for q in w: q['net'] = len(w) > 1
    return s
_make = make
def make(name):
    """adds: pair_GAP_MU (two soft discs, one pushed to the other), rigidsheet_GAP (thin, pushed)"""
    a = name.split('_'); s = Scene(); T1 = lambda p: tilt([p])[0]
    if a[0] not in ('pair', 'rigidsheet'): return _make(name)
    s.poly(tilt(BOX), 0, -1); s.region(0, 'keep', T1((8.7, .3)))
    if a[0] == 'pair':
        g = float(a[1])
        for k, c, f in ((1, (3.3, 3.), (1., .3)), (2, (3.3+1.6+g, 3.), (0., 0.))): s.disc(T1(c), .8, k, 0); s.region(k, 'keep', T1(c), mu=float(a[2]), f=f)
    else: g = float(a[1]); c = (4.3, g+.025); s.poly(tilt(rect(c, 1.5, .025)), 1, 0); s.region(1, 'rigid', T1(c), c=T1(c), F=(1., .3, 0.))
    return s
