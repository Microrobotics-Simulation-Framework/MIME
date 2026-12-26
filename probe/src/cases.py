"""scenes, laws and loads; one driver for the two codes and the fitted-mesh reference"""
import math, numpy as np, iface
PH = .3; C0 = np.array([4.1, 3.3]); LX, LY = 6., 4.5
T = np.array([[math.cos(PH), -math.sin(PH)], [math.sin(PH), math.cos(PH)]])
def pl(q): return C0+(np.atleast_2d(np.asarray(q, float))-[LX/2, LY/2])@T.T             # room's own frame -> plane
def fr(X): return (X-C0)@T+[LX/2, LY/2]
ROOM = pl([[0, 0], [LX, 0], [LX, LY], [0, LY]])
def rbox(cx, y0, a, b, r, n=3):
    o = []
    for (x, y), t in zip(((cx+a/2-r, y0+r), (cx+a/2-r, y0+b-r), (cx-a/2+r, y0+b-r), (cx-a/2+r, y0+r)), (-90, 0, 90, 180)):
        for k in range(n+1): w = math.radians(t+90*k/n); o.append([x+r*math.cos(w), y+r*math.sin(w)])
    return pl(o)
def wedge(cx, y0, tilt=.35):
    a = np.array([[0, 0], [1.5, .9], [.6, 1.7]]); c, s = math.cos(tilt), math.sin(tilt); a = a@np.array([[c, s], [-s, c]]); return pl(a+[cx, y0]-[0, a[:, 1].min()])
def hexa(cx, y0): return pl(np.array([[-.9, .3], [.2, 0], [1.1, .5], [.8, 1.3], [-.3, 1.6], [-1., 1.]])+[cx, y0])
def slot(w, t, tall=False):
    """two blocks from floor and top: slot w wide, t long, room open at both ends"""
    x, m = LX/2, .45*LY; e = 1e-9; b1, b2 = [[x-t/2, 0], [x+t/2, 0], [x+t/2, m-w/2], [x-t/2, m-w/2]], [[x-t/2, m+w/2], [x+t/2, m+w/2], [x+t/2, LY], [x-t/2, LY]]
    lo = lambda b: [[p[0], p[1]-(.2 if p[1] < 1e-6 else 0)+(.2 if p[1] > LY-1e-6 else 0)] for p in b]
    room = [[0, 0], b1[0], b1[3], b1[2], b1[1], [LX, 0], [LX, LY], b2[2], b2[1], b2[0], b2[3], [0, LY]]; R = pl([[0, LY], [0, 0]]), pl([[LX, 0], [LX, LY]])
    return dict(hull=ROOM.tolist(), blocks=[pl(lo(b1)).tolist(), pl(lo(b2)).tolist()], rooms=[pl(room).tolist()], ends=[[*R[0][0], *R[0][1]], [*R[1][0], *R[1][1]]])
def scene(wall=None, V=None):
    w = wall or dict(hull=ROOM.tolist(), blocks=[], rooms=[ROOM.tolist()], ends=[]); s = [] if V is None else [dict(body=0, ref=V.mean(0).tolist(), disc=None, rim=[V.tolist()], conv=[V.tolist()])]
    return dict(name='g', group='g', rho=0., wall=w, solids=s, paths=[dict(v=[0]*3, a=[0]*3, om=0., ph=0.)], probe=[], travel=1.)
def pull(X):
    """wanted velocity of the tether: down on the wall, along, turning and stretching"""
    q = fr(X)-[3., 1.]; v = np.stack([.6+.5*q[:, 1]-.4*q[:, 0], -.8+.3*q[:, 0]-.3*q[:, 1]], 1)@T.T; return v.T
def pump(X):
    q = fr(X)-[1.3, 3.2]; e = 1+0*q[:, 0]; return (np.stack([1.*e, -.5*e], 1)@T.T).T
def kpump(X): q = fr(X)-[1.3, 3.2]; return 20*np.exp(-(q**2).sum(1)/.5)
def carreau(n, g0=.3): return lambda r2: (1+r2/g0**2)**((n-1)/2)
def case(name):
    """name -> dict(kind, polygon, numbers): soft_shape_gap_G_lam | por_gap_k | thin_w_n_P | newt_w_P"""
    a = name.split('_')
    if a[0] == 'soft': g = float(a[2]); V = rbox(3., g, 1.8, 1.2, .3) if a[1] == 'box' else wedge(2.6, g); return dict(kind='soft', V=V, G=float(a[3]), lam=float(a[4]), kb=30., gap=g)
    if a[0] == 'sheet': t = float(a[1]); return dict(kind='soft', V=rbox(3., 1.5, 1.8, t, .3*t), G=float(a[2]), lam=float(a[3]), kb=30., gap=1.5)        # free thin sheet, t thick
    if a[0] == 'por': g = float(a[1]); return dict(kind='por', V=hexa(3.6, g), k=float(a[2]), gap=g)
    if a[0] == 'thin': return dict(kind='thin', w=float(a[1]), n=float(a[2]), P=float(a[3]), gap=float(a[1]), t=.5)
def probes(c):
    """points for the velocity: even over the room, and a second set in the narrow place"""
    x, y = (np.arange(48)+.5)/48*LX, (np.arange(36)+.5)/36*LY; A = np.array([[a, b] for a in x for b in y]); g = c['gap']
    if c['kind'] == 'thin': m = abs(A[:, 0]-LX/2) > c['t']/2+1e-3; A = A[m]; B = np.array([[LX/2+u*c['t'], .45*LY+v*g] for u in (-.4, -.2, 0, .2, .4) for v in (-.4, -.25, 0, .25, .4)])
    else: z = 3. if c['kind'] == 'soft' else 3.8; B = np.array([[z+u, v*g] for u in np.linspace(-.5, .5, 11) for v in (.15, .3, .5, .7, .85)])
    return pl(A), pl(B)
