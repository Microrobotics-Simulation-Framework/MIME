"""attack scenes. get(name) -> scene, fine points for the fitted mesh"""
import math, numpy as np, mscene as ms
from mscene import mat, bar, disc, rot, PLAIN, scene
S3 = mat(1., lam=3.)
def ribbon(mid, t):
    """band of thickness t about a middle line (open polyline)"""
    M = np.asarray(mid, float); d = np.diff(M, axis=0); d /= np.hypot(*d.T)[:, None]; n = np.stack([-d[:, 1], d[:, 0]], 1); N = [n[0]]
    for a, b in zip(n[:-1], n[1:]): N.append((a+b)/(1+a@b))
    N.append(n[-1]); N = np.array(N)*t/2; P = np.concatenate([M-N, (M+N)[::-1]]); return P
def wedge(cx, cy, deg, r=.8, turn=0.):
    """pie-like many-sided body with a tip angle deg at (cx, cy) lying in the direction turn"""
    k = max(2, int(math.ceil(deg/60))); a = turn+np.radians(np.linspace(0, deg, k+1)); return np.concatenate([[[cx, cy]], np.stack([cx+r*np.cos(a), cy+r*np.sin(a)], 1)])
def get(n):
    sc, f = get_(n); return sc, [(rot(p, .3)+np.array([1.1, .7]), a, g) for p, a, g in f]
def get_(n):
    O = ms.openset(); fine = []
    if n in O: return O[n], fine
    p = n.split('_'); k = p[0]
    if k == 'ngon':                                                      # ngon_sides_mu[_gap]
        P = disc(3, 2, .5, int(p[1])); P = ms.drop(P, float(p[3])) if len(p) > 3 else P; return scene(n, PLAIN, [(P, mat(None if p[2] == 'r' else float(p[2])))]), fine
    if k == 'ell': t = 2*np.pi*np.arange(int(p[1]))/int(p[1]); return scene(n, PLAIN, [(np.stack([3+.9*np.cos(t), 2+.25*np.sin(t)], 1), mat(float(p[2])))]), fine
    if k == 'star': m = int(p[1]); t = 2*np.pi*np.arange(m)/m; r = .6*(1+.3*np.cos(5*t)); return scene(n, PLAIN, [(np.stack([3+r*np.cos(t), 2+r*np.sin(t)], 1), mat(float(p[2])))]), fine
    if k == 'wall':                                                      # wall_angle_mu: a body whose side meets the floor at that angle (both sides), foot .8 wide
        a = math.radians(float(p[1])); c = math.cos(a)/math.sin(a); H = .5 if c < 0 else min(.5, .35/max(c, 1e-9)); H = min(H, .9/abs(c)) if c < 0 else H; P = [[2.6, 0], [3.4, 0], [3.4-H*c, H], [2.6+H*c, H]]; return scene(n, PLAIN, [(P, mat(float(p[2])))]), fine
    if k == 'lift': a = float(p[1]); sc, f = get_('wall_%s_%s' % (p[1], p[2])); Q = [rot(np.array(b['poly'])-np.array([1.1, .7]), -.3)+[0, float(p[3])] for b in sc['bodies']]; return scene(n, PLAIN, [(Q[0], mat(float(p[2])))]), fine   # the same body, lifted by a gap
    if k == 'shelf':                                                      # shelf_angle_side: foot .8 wide, one side straight up, the other leaning over by the angle, slanted side of given length
        a = math.radians(180-float(p[1])); l = float(p[2]); return scene(n, PLAIN, [(np.array([[2.6, 0], [3.4, 0], [3.4+l*math.cos(a), l*math.sin(a)], [2.6, l*math.sin(a)]]), mat(1.))]), fine
    if k == 'riser': g = float(p[1]); return scene(n, PLAIN, [(np.array([[2.6, 0], [3.4, 0], [3.4, g], [3.4+.9, g+.3276], [2.6-.9, g+.3276], [2.6, g]]), mat(1.))]), fine
    if k == 'onplate': sc, f = get_('wall_160_1'); Q = rot(np.array(sc['bodies'][0]['poly'])-np.array([1.1, .7]), -.3)+[0, .5]; return scene(n, PLAIN, [(Q, mat(1.)), (np.array([[1.2, .3], [4.8, .3], [4.8, .5], [1.2, .5]]), mat(None if p[1] == 'r' else float(p[1])))]), fine
    if k == 'two':                                                       # two_angle_muA_muB: two wedges share a point and a side: angles deg and 180-deg or 360-deg-90
        a = float(p[1]); b = min(350-a, 90.) if a > 200 else 180.-a if a < 160 else 60.; return scene(n, PLAIN, [(wedge(3, 2.2, a, .8, .2), mat(float(p[2]))), (wedge(3, 2.2, b, .8, .2-math.radians(b)), mat(float(p[3])))]), fine
    if k in ('sheet', 'sheetc'):                                          # sheet_t_mu[_gap]: straight sheet 1.8 long
        t = float(p[1]); m = mat(float(p[2])) if k == 'sheet' else mat(float(p[2]), lam=3*float(p[2])); g = float(p[3]) if len(p) > 3 else 2.; P = bar(3, g+t/2, 1.8, t); return scene(n, PLAIN, [(P, m)], [1] if m['lam'] else ()), [(P, t/2, .35)]+line(P, t)+(line(P, g) if 0 < g < 1 else [])
    if k == 'pair': t, g = float(p[1]), float(p[2]); A, B = bar(3, 2, 1.8, t), bar(3.2, 2+t+g, 1.8, t); return scene(n, PLAIN, [(A, mat(float(p[3]))), (B, mat(float(p[3])))]), line(A, min(t, g))+line(B, min(t, g))
    if k in ('fold', 'foldc'):                                             # hairpin: two legs 1.2 long, inner gap g, thickness t
        t, g, m = map(float, p[1:4]); R = (g+t)/2; a = np.linspace(-math.pi/2, math.pi/2, 13); M = np.concatenate([[[2.4, 2-R]], np.stack([3.6+R*np.cos(a), 2+R*np.sin(a)], 1), [[2.4, 2+R]]]); P = ribbon(M, t)
        return scene(n, PLAIN, [(P, mat(m) if k == 'fold' else mat(m, lam=3*m))], () if k == 'fold' else [1]), line(P, min(t, g))
    if k == 'roll':                                                       # spiral, 1.75 turns, pitch t+g
        t, g, m = map(float, p[1:4]); a = np.linspace(0, 3.5*math.pi, 64); r = .15+(t+g)*a/(2*math.pi); P = ribbon(np.stack([3+r*np.cos(a), 2+r*np.sin(a)], 1), t); return scene(n, PLAIN, [(P, mat(m))]), line(P, min(t, g))
    if k == 'fork': t, m = float(p[1]), float(p[2]); q = t/2; P = [[2, 2-q], [3, 2-q], [3.9, 1.55-q], [3.9, 1.55+q], [3.1, 2], [3.9, 2.45-q], [3.9, 2.45+q], [3, 2+q], [2, 2+q]]; return scene(n, PLAIN, [(P, mat(m))]), line(P, t)
    if k == 'step':                                                       # step_kind_i: shape i of a run of small changes
        i = int(p[2]); e = 1e-4*i
        if p[1] == 'grow': return scene(n, PLAIN, [(bar(3, .3, 1.4497+e, .3), mat(1.))]), fine                                        # outline 3.4994 + 2e: node count changes near 3.5 -> 14.5 nodes
        if p[1] == 'grow2': return scene(n, PLAIN, [(bar(3, .3, 1.512+e, .3), mat(1.))]), fine                                       # outline 3.624 + 2e: 14 nodes become 15 at i = 5
        if p[1] == 'bare': return scene(n, PLAIN, [(bar(3, .3, 1.4, .3), mat(1.))]), fine
        if p[1] == 'split': P = np.array(bar(3, .3, 1.4, .3)); return scene(n, PLAIN, [(np.insert(P, 1, [[3, .15-max(0, e-5e-4)]], 0), mat(1.))]), fine       # a straight side gains a corner that turns slowly
        if p[1] == 'chip': P = np.array(bar(3, .3, 1.4, .3)); c = max(e-5e-4, 0); Q = P if c == 0 else np.concatenate([P[:2], [P[2]-[0, c], P[2]-[c, 0]], P[3:]]); return scene(n, PLAIN, [(Q, mat(1.))]), fine   # a corner cut off by c
        if p[1] == 'slide': return scene(n, PLAIN, [(bar(2.6, 1.9, .8, .4), mat(1.)), (bar(3.2+e-5e-4, 2.3, .8, .4), mat(10.))]), fine  # one block slides on the other
        if p[1] == 'land': return scene(n, PLAIN, [(bar(3, .2+max(0, 1e-3-e), 1.4, .4), mat(1.))]), fine
        if p[1] == 'peel': return scene(n, PLAIN, [(bar(3, .2, 1.4, .4) if e == 0 else np.array([[2.3, 0], [3.7, e], [3.7, .4], [2.3, .4]]), mat(1.))]), fine   # one end lifts off the floor
    raise KeyError(n)
def line(P, d):
    """points along an outline, mesh size d/2.5 there"""
    P = np.asarray(P, float); o = []
    for a, b in zip(P, np.roll(P, -1, 0)): L = np.hypot(*(b-a)); m = int(L/max(d/2, 1e-3))+2; o.append(a+np.linspace(0, 1, m)[:, None]*(b-a))
    return [(np.concatenate(o), max(d/2.5, 1e-3), .4)]
