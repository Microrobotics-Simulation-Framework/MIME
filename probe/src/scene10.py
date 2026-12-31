"""scene10.py: reads scenes.json. No reference value here. numpy only.
d = load('corner'); rho = d['rho']['FLAGSHIP']; pose(d)(t), rate(d)(t): places (n,3) = x y angle, speeds (n,3) of told bodies; push(d, rho)(t): outer force and torque (n,3) on free bodies;
mass(d, rho): (n,3) mass, mass, moment. Boxes are about their middle, angle anticlockwise. Fluid and bodies are at rest at t = 0. Room: 0..W, 0..H, walls at rest. Viscosity mu. Fluid density rho."""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def load(n, f=None): return dict(json.load(open(f or os.path.join(H, 'scenes.json')))[n], name=n)
def ramp(t, tr=.25):                                # way and speed of a smooth start to speed 1
    z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
def pose(d): q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); return lambda t: q0+ramp(t)[0]*V
def rate(d): V = np.array(d['move']['V'], float); return lambda t: ramp(t)[1]*V
def push(d, rho):
    p, T = np.array(d['move']['push_per_density'], float)*rho, d['move']['push_time']
    def F(t): z = min(max(t/T, 0.), 1.); return p*6*z*(1-z)
    return F
def mass(d, rho):
    o = []
    for b, r in zip(d['bodies'], d['move']['density_ratio']): A, J = (np.pi*b['R']**2, np.pi*b['R']**4/2) if 'R' in b else (b['box'][0]*b['box'][1], b['box'][0]*b['box'][1]*(b['box'][0]**2+b['box'][1]**2)/12); o.append([r*rho*A, r*rho*A, r*rho*J])
    return np.array(o)
def corners(b, q): c, s = np.cos(q[2]), np.sin(q[2]); return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array(b['box'])/2@np.array([[c, s], [-s, c]])+q[:2]
def _bd(x, b, q): c, s = np.cos(q[2]), np.sin(q[2]); y = (x-q[:2])@np.array([[c, -s], [s, c]]); e = abs(y)-np.array(b['box'])/2; return np.hypot(*np.maximum(e, 0).T)+np.minimum(e.max(1), 0)
def gap(d, q):                                      # least gap: body to body, body to wall. Negative: they overlap
    B = d['bodies']; W, Hh = d['room']; g, w = 9., 9.
    for i, b in enumerate(B):
        P = corners(b, q[i]) if 'box' in b else None; w = min(w, *((q[i, 0]-b['R'], W-q[i, 0]-b['R'], q[i, 1]-b['R'], Hh-q[i, 1]-b['R']) if P is None else (P[:, 0].min(), W-P[:, 0].max(), P[:, 1].min(), Hh-P[:, 1].max())))
        for j in range(i):
            c = B[j]; Q = corners(c, q[j]) if 'box' in c else None
            g = min(g, np.hypot(*(q[i]-q[j])[:2])-b['R']-c['R'] if P is None and Q is None else _bd(q[i:i+1, :2], c, q[j])[0]-b['R'] if P is None else _bd(q[j:j+1, :2], b, q[i])[0]-c['R'] if Q is None else min(_bd(P, c, q[j]).min(), _bd(Q, b, q[i]).min()))
    return float(g), float(w)
def away(t, g, near=.05, after=.05):                # free pairs: times at which speeds are judged: before the gap falls under `near`, and from `after` past the moment it stops closing fast
    k = np.flatnonzero(np.asarray(g) < near)
    if not len(k): return np.ones(len(t), bool)
    i = k[np.argmax(np.asarray(g)[k] < 1.5*min(g))]; return (np.arange(len(t)) < k[0]) | (np.asarray(t) > t[i]+after)
