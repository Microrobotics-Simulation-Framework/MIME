"""Scenes shared by the two codes: axis-parallel boxes in a box. Every scene: size L, walls present (6 flags), bodies = list of lists of boxes."""
import numpy as np
def B(*r): return np.array(r, float)
def scene(name, G=0.):
    L = np.array([6., 6., 5.]); walls = [1]*6     # x0 x1 y0 y1 z0 z1
    z = (1.55, 2.45); R = np.array([4.2, 4.4, 4.])   # a close room: little can pass outside the ring
    U = [B((.3,3.9),(.3,1.2),z), B((.3,1.2),(1.2,3.0),z), B((3.0,3.9),(1.2,3.0),z)]
    lid = lambda g: B((.3,3.9),(3.0+g,3.9+g),z)
    ez = np.array([0,0,1.]); o = np.zeros(3)
    s = dict(L=L, walls=walls, port=False, jet=None, brk=[[],[],[]])
    if name == 'ring':   # one body, closed
        s.update(L=R, bodies=[U+[lid(0.)]], vel=[ez])
    elif name == 'cring':  # one body with a mouth of width G at both legs (one name for all four bars)
        s.update(L=R, bodies=[U+[lid(G)]], vel=[ez])
    elif name == 'ulid':   # the same shape as two bodies
        s.update(L=R, bodies=[U, [lid(G)]], vel=[ez, ez])
    elif name == 'floor':  # the ring over the floor, sliding; room not symmetric, so fluid passes through the hole
        f = [q.copy() for q in U+[lid(0.)]]
        for q in f: q[2] += G-1.55
        s.update(L=np.array([5.2,4.4,4.]), bodies=[f], vel=[np.array([1.,0,0])])
    elif name == 'pipe':
        s.update(L=np.array([4.,4.,5.]), walls=[1,1,1,1,0,0], port=True, bodies=[[B((1.1,2.3),(1.3,2.6),(1.9,3.0))]], vel=[o])
    elif name == 'duct':
        s.update(L=np.array([4.,4.,5.]), walls=[1,1,1,1,0,0], port=True, bodies=[], vel=[])
    elif name == 'two':
        s.update(L=np.array([6.,5.,5.]), bodies=[[B((1.3,2.6),(1.7,3.2),(1.6,3.1))],[B((3.0,4.4),(1.9,3.4),(1.8,3.2))]], vel=[np.array([1.,0,0]), o])
    elif name == 'jet':
        s.update(L=np.array([6.,5.,5.]), bodies=[[B((1.1,2.2),(1.4,3.6),(1.4,3.6))],[B((3.9,4.9),(1.4,3.6),(1.4,3.6))]], vel=[o,o],
                 jet=(2.2,3.9,2.5,2.5,.9))
        s['brk'] = [[], [1.6,3.4], [1.6,3.4]]
    else: raise SystemExit(name)
    return s
def jetprof(s, y, z):
    x0,x1,yc,zc,r = s['jet']; a=(y-yc)/r; b=(z-zc)/r
    p = np.where(abs(a)<1,(1-a*a)**2,0.); q = np.where(abs(b)<1,(1-b*b)**2,0.)
    dp = np.where(abs(a)<1,-4*a*(1-a*a),0.)/r; dq = np.where(abs(b)<1,-4*b*(1-b*b),0.)/r
    return p*q, dp*q, p*dq
def breaks(s):
    out = []
    for a in range(3):
        c = {0., s['L'][a]} | set(s['brk'][a])
        for b in s['bodies']:
            for x in b: c |= {x[a,0], x[a,1]}
        c = sorted(c); d = [c[0]]
        for v in c[1:]:
            if v-d[-1] > 1e-12: d.append(v)
        out.append(np.array(d))
    return out
def grade(c, hmax, dmin, r):
    """cut [c_i,c_i+1] geometrically towards both ends down to dmin, no piece over hmax"""
    g = [c[0]]
    for a,b in zip(c[:-1],c[1:]):
        w = b-a; left = []; d = dmin
        while d < w/2*0.75: left.append(d); d /= r
        pts = [0.]+left+[w/2]; pts = pts+[w-p for p in pts[-2::-1]]
        if w <= 2*dmin: pts = [0.,w]
        for p,q in zip(pts[:-1],pts[1:]):
            m = max(1,int(np.ceil((q-p)/hmax-1e-9)))
            g += [a+p+(q-p)*k/m for k in range(1,m+1)]
        g[-1] = b
    return np.array(g)
def insolid(s, x, y, z):
    r = np.zeros(np.broadcast(x,y,z).shape, bool)
    for b in s['bodies']:
        for q in b: r |= (x>q[0,0])&(x<q[0,1])&(y>q[1,0])&(y<q[1,1])&(z>q[2,0])&(z<q[2,1])
    return r
