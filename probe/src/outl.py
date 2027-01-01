# outlines: closed, anticlockwise lists of pieces. ('L', p0, p1) or ('A', c, R, a0, a1): a1 > a0 bulges out, a1 < a0 is hollow
import numpy as np
def L(p, q): return ('L', np.array(p, float), np.array(q, float))
def A(c, R, a0, a1): return ('A', np.array(c, float), float(R), float(a0), float(a1))
def poly(P): P = np.array(P, float); return [L(P[i], P[(i+1) % len(P)]) for i in range(len(P))]
def ends(s):
    if s[0] == 'L': return s[1], s[2]
    c, R, a, b = s[1:]; e = lambda t: c + R*np.array([np.cos(t), np.sin(t)]); return e(a), e(b)
def dirs(s):
    if s[0] == 'L': d = (s[2]-s[1])/np.linalg.norm(s[2]-s[1]); return d, d
    c, R, a, b = s[1:]; g = np.sign(b-a); e = lambda t: g*np.array([-np.sin(t), np.cos(t)]); return e(a), e(b)
def corners(segs, tol=1e-6):
    out = []
    for i, s in enumerate(segs):
        if len(segs) == 1: break
        d0 = dirs(segs[i-1])[1]; d1 = dirs(s)[0]
        if abs(d0[0]*d1[1]-d0[1]*d1[0]) > tol or d0@d1 < 0: out.append(ends(s)[0])
    return np.array(out).reshape(-1, 2)
def move(segs, ang, sh):
    c, s = np.cos(ang), np.sin(ang); Q = np.array([[c, -s], [s, c]]); sh = np.array(sh, float)
    return [('L', Q@g[1]+sh, Q@g[2]+sh) if g[0] == 'L' else ('A', Q@g[1]+sh, g[2], g[3]+ang, g[4]+ang) for g in segs]
def sample(segs, n=4001):
    P = []
    for s in segs:
        t = np.linspace(0, 1, n)[:, None]
        if s[0] == 'L': P.append(s[1]+t*(s[2]-s[1]))
        else: th = s[3]+t[:, 0]*(s[4]-s[3]); P.append(s[1]+s[2]*np.stack([np.cos(th), np.sin(th)], 1))
    return np.concatenate(P)
def low(segs):  # exact lowest point
    y = []
    for s in segs:
        y += [ends(s)[0][1], ends(s)[1][1]]
        if s[0] == 'A':
            a, b = sorted(s[3:5]); k = np.ceil((a+np.pi/2)/(2*np.pi)); t = -np.pi/2+2*np.pi*k
            if t <= b: y.append(s[1][1]-s[2])
    return min(y)
def dist(segs, x):  # plain distance from points x to the outline
    d = np.full(len(x), np.inf)
    for s in segs:
        if s[0] == 'L':
            e = s[2]-s[1]; t = np.clip(((x-s[1])@e)/(e@e), 0, 1); d = np.minimum(d, np.linalg.norm(x-s[1]-t[:, None]*e, axis=1))
        else:
            r = x-s[1]; rr = np.hypot(r[:, 0], r[:, 1]); a, b = sorted(s[3:5])
            th = np.arctan2(r[:, 1], r[:, 0]); k = np.ceil((a-th)/(2*np.pi)); ins = th+2*np.pi*k <= b+1e-14
            p, q = ends(s); dd = np.minimum(np.linalg.norm(x-p, axis=1), np.linalg.norm(x-q, axis=1))
            d = np.minimum(d, np.where(ins, abs(rr-s[2]), dd))
    return d
def cut(segs, h, hollow_out=False):
    """boundary points by the size function h(points); arcs: points on the curve (hollow_out: hollow arcs by their tangents)."""
    out = []
    for s in segs:
        t = np.linspace(0, 1, 20001)
        # finer sampling toward the ends
        t = (1-np.cos(np.pi*t))/2; t = (1-np.cos(np.pi*t))/2
        if s[0] == 'L': X = s[1]+t[:, None]*(s[2]-s[1]); ln = np.linalg.norm(s[2]-s[1])
        else: th = s[3]+t*(s[4]-s[3]); X = s[1]+s[2]*np.stack([np.cos(th), np.sin(th)], 1); ln = s[2]*abs(s[4]-s[3])
        w = 1/h(X); I = np.concatenate([[0], np.cumsum((w[1:]+w[:-1])/2*np.diff(t))])*ln; n = max(int(np.ceil(I[-1]-1e-9)), 1)
        if s[0] == 'A': n = max(n, int(np.ceil(abs(s[4]-s[3])/1.0)), 3 if len(segs) == 1 else 1)
        tt = np.interp(np.arange(n+1)*I[-1]/n, I, t); tt[0] = 0; tt[-1] = 1
        if s[0] == 'L': P = s[1]+tt[:, None]*(s[2]-s[1]); tag = [None]*n
        else:
            th = s[3]+tt*(s[4]-s[3]); e = lambda a, R: s[1]+R*np.stack([np.cos(a), np.sin(a)], 1)
            if hollow_out and s[4] < s[3]:
                m = (th[1:]+th[:-1])/2; P = np.concatenate([e(th[:1], s[2]), np.stack([e(m[i:i+1], s[2]/np.cos((th[i+1]-th[i])/2))[0] for i in range(n)]), e(th[-1:], s[2])])
            else: P = e(th, s[2])
        out.append(P)
    return out
def body(name, p=0.0):
    pi = np.pi; d = pi/180
    if name == 'disc': return [A((0, 0), p or .8, 0, 2*pi)]
    if name == 'box': return poly([(-1, -.8), (1, -.8), (1, .8), (-1, .8)])
    if name == 'half': return [A((0, 0), .8, 0, pi), L((-.8, 0), (.8, 0))]           # flat side down
    if name == 'pie': w = 15*d; R = 1.2; a, b = pi/2-w, pi/2+w; e = lambda t: (R*np.cos(t), R*np.sin(t)); return [L((0, 0), e(a)), A((0, 0), R, a, b), L(e(b), (0, 0))]  # tip down
    if name == 'flat': t = np.arccos(.6); e = lambda a: (.8*np.cos(a), .8*np.sin(a)); return [A((0, 0), .8, -pi/2+t, 1.5*pi-t), L(e(1.5*pi-t), e(-pi/2+t))]  # flat down
    if name == 'dent': # box with a round hollow (radius p, default .5, depth half of it) in its lower side
        R = p or .5; a = 60*d; x = R*np.sin(a); c = (0, -.8-R*np.cos(a)); 
        return [L((-1, -.8), (-x, -.8)), A(c, R, pi/2+a, pi/2-a), L((x, -.8), (1, -.8)), L((1, -.8), (1, .8)), L((1, .8), (-1, .8)), L((-1, .8), (-1, -.8))]
    if name == 'vee':  # box with a sharp hollow corner (90 degrees) in its lower side
        return poly([(-1, -.8), (-.4, -.8), (0, -.4), (.4, -.8), (1, -.8), (1, .8), (-1, .8)])
    if name == 'moon': # crescent: outer circle .8, inner hollow circle through (+-.6, ..) bulging the same way; horns down
        y = np.sqrt(.64-.36); a = np.arctan2(-y, .6); r = .65; yc = -y-np.sqrt(r*r-.36); b = np.arctan2(-y-yc, .6)
        return [A((0, 0), .8, a, pi-a), A((0, yc), r, pi-b, b)]
    if name == 'bent': # box whose lower side has a corner of p degrees in its middle
        h = np.tan((180-p)/2*d); return poly([(-1, -.8), (0, -.8-h), (1, -.8), (1, .8), (-1, .8)]) if p < 180 else poly([(-1, -.8), (1, -.8), (1, .8), (-1, .8)])
    if name == 'soft': # box with corners rounded by radius p
        r = p; X, Y = 1-r, .8-r
        return [L((-X, -.8), (X, -.8)), A((X, -Y), r, -pi/2, 0), L((1, -Y), (1, Y)), A((X, Y), r, 0, pi/2), L((X, .8), (-X, .8)), A((-X, Y), r, pi/2, pi), L((-1, Y), (-1, -Y)), A((-X, -Y), r, pi, 1.5*pi)]
    if name == 'fin':  # thin, 1.6 long, p thick (default .05): flat end at the left, round tip at the right
        r = (p or .05)/2; return [L((-.8, -r), (.8-r, -r)), A((.8-r, 0), r, -pi/2, pi/2), L((.8-r, r), (-.8, r)), L((-.8, r), (-.8, -r))]
    if name == 'tip':  # slice of opening p degrees, tip down, length 1.2
        w = p/2*d; R = 1.2; a, b = pi/2-w, pi/2+w; e = lambda t: (R*np.cos(t), R*np.sin(t)); return [L((0, 0), e(a)), A((0, 0), R, a, b), L(e(b), (0, 0))]
    if name == 'cup':  # all straight: two sharp feet and a sharp hollow between them
        return poly([(-.8, 0), (0, .5), (.8, 0), (.8, 1), (-.8, 1)])
    if name == 'oval': # four arcs, smooth joints
        b = np.arctan2(.6, .5); S = .3+np.hypot(.5, .6); return [A((.5, 0), .3, -b, b), A((0, -.6), S, b, pi-b), A((-.5, 0), .3, pi-b, pi+b), A((0, .6), S, pi+b, 2*pi-b)]
    if name == 'lens': # two round sides meeting in two corners; half width .8, half height p
        h = p or .3; R = (.64+h*h)/(2*h); a = np.arcsin(.8/R); return [A((0, R-h), R, -pi/2-a, -pi/2+a), A((0, h-R), R, pi/2-a, pi/2+a)]
    raise ValueError(name)
