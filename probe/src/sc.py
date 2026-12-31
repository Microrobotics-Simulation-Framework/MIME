"""sc.py: scenes from sp.json (discs {'R':r}, boxes {'box':[w,h]}, places q0, a told motion) for two programs: form() and ref()"""
import json, os, numpy as np
def ramp(t, tr=.25): z = min(max(t / tr, 0.), 1.); return (tr * (z**3 - z**4 / 2) if t < tr else tr / 2 + t - tr), z * z * (3 - 2 * z)
def load(n):
    for f in ('sp.json', 'ctl.json'):
        d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)))
        if n in d: return d[n]
def motion(d):
    q0 = np.array(d['q0'], float); m = d['move']; k = m['kind']
    if k == 'line': V = np.array(m['V'], float); return lambda t: q0 + ramp(t)[0] * V, lambda t: ramp(t)[1] * V
    if k == 'film':                             # body i along the line of centres, gap g0 -> g1 by equal factors in time, smooth start and end
        i, g0, g1, a, b = m['i'], m['g0'], m['g1'], m['a'], m['b']; n = np.array([*m['n'], 0.]); L = np.log(g1 / g0)
        def S(t): z = min(max((t - a) / (b - a), 0.), 1.); return z**3 * (10 - 15 * z + 6 * z * z), 30 * z * z * (1 - z)**2 / (b - a)
        def pose(t): q = q0.copy(); q[i] = q[i] + n * (g0 * np.exp(L * S(t)[0]) - g0); return q
        def rate(t): v = 0 * q0; s, r = S(t); v[i] = n * g0 * np.exp(L * s) * L * r; return v
        return pose, rate
    if k == 'orbit':                            # body i round a centre at speed 1, radius r, start angle p
        i, c, r, p, sg = m['i'], np.array(m['c']), m['r'], m['p'], m['sg']
        def pose(t): q = q0.copy(); a = p + sg * ramp(t)[0] / r; q[i, :2] = c + r * np.array([np.cos(a), np.sin(a)]); return q
        def rate(t): v = 0 * q0; a = p + sg * ramp(t)[0] / r; v[i, :2] = sg * ramp(t)[1] * np.array([-np.sin(a), np.cos(a)]); return v
        return pose, rate
    if k == 'stop': V = np.array(m['V'], float); ts = m['ts']; return lambda t: q0 + ramp(min(t, ts))[0] * V, lambda t: (ramp(t)[1] if t < ts + 1e-9 else 0.) * V
def form(d, o):
    if int(o.pop('tri', 0)):                    # the body grid of split triangles (sptri.py) in place of the straight one
        import sptri; return sptri.build(d, o)
    import multi as m; f = lambda k, v: float(o.pop(k, v)); H = f('H', .5); box = any('box' in b for b in d['bodies']); lay = f('lay', (1.2 if H > .3 else .8) if box else 3 * H); B = min(f('B', 2 * H), lay); h0, g, lev = f('h0', .015), f('g', .4), f('lev', H / .25); sh = np.array([f('sx', 0), f('sy', 0), 0]); bod = []; corner = box and len(d['bodies']) > 1
    m.HDEG = int(o.pop('deg', 3)); m.KF = int(o.pop('KF', 20 if corner else 11)); m.SLOPE = int(o.pop('slope', 1)); m.FAN = int(o.pop('FAN', 11))
    if corner: o.setdefault('gt', 8); o.setdefault('gs', 8)
    for b in d['bodies']: bod.append(m.Disc(b['R'], lay, B, H, h0=min(h0, .3 * b['R']), g=g, lev=lev) if 'R' in b else m.Box(b['box'], lay, B, H, h0=f('hc', .003), g=f('gc', .8), lev=f('levc', H / .5)))
    p, r = motion(d); s = m.Many(d['room'], H, bod, rho=d['rho'] * f('dens', 1), rb=0., **{k: (int if k in ('gt', 'gs', 'gr') else float)(o.pop(k)) for k in ('gt', 'gs', 'gr', 'tau', 'chi0', 'Lw') if k in o}); return s, (lambda t: p(t) + sh), r, float(o.pop('T', d['T']))
SAG = .003
def outline(R, D):                              # disc of the true area; sides from the angle-wise least distance D(a) to anything over the whole march
    a = np.linspace(0, 2 * np.pi, 20001); h = np.minimum(2 * np.pi * R / 200, np.sqrt(SAG * R * np.maximum(D(a), 1e-7))); G = np.r_[0, np.cumsum((1 / h[1:] + 1 / h[:-1]) / 2 * np.diff(a) * R)]; n = int(np.ceil(G[-1])); a = np.interp(np.arange(n) * G[-1] / n, G, a); e = np.diff(np.r_[a, a[0] + 2 * np.pi]); l = np.roll(e, 1); return R * np.stack([np.cos(a), np.sin(a)], 1) * (1 + (e**2 + l**2) / 24)[:, None]
def ref(d, o):
    p, r = motion(d); B = d['bodies']; n = len(B); T = float(o.pop('T', d['T'])); roll = int(o.pop('roll', n == 2 and all('R' in b for b in B))); q0 = p(0.); W, Hh = d['room']
    ph = lambda t: (lambda e: np.unwrap(np.r_[ph0, np.arctan2(e[1], e[0])])[-1] - ph0)(p(t)[1, :2] - p(t)[0, :2]); e = q0[1, :2] - q0[0, :2] if n > 1 else [1, 0]; ph0 = np.arctan2(e[1], e[0]); rl = (lambda t: ph(t) - (p(t) - q0)[:, 2]) if roll == 1 else (lambda t: -(p(t) - q0)[:, 2]) if roll == 2 else (lambda t: np.zeros(n)); sh = []; dist = lambda x, b, q: np.hypot(*(x - q[:2]).T) - b['R'] if 'R' in b else boxd(x, b['box'], q)
    for i, b in enumerate(B):
        if 'box' in b: w, h = b['box']; sh.append(np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2); continue
        def D(a, i=i, b=b):
            m = np.full(len(a), 1e9)
            for t in np.linspace(0, T, 161):
                q = p(t); u = a + q[i, 2] + rl(t)[i]; x = q[i, :2] + b['R'] * np.stack([np.cos(u), np.sin(u)], 1); m = np.minimum(m, np.min([x[:, 0], W - x[:, 0], x[:, 1], Hh - x[:, 1]] + [dist(x, B[j], q[j]) for j in range(n) if j != i], 0))
            return m
        sh.append(outline(b['R'], D))
    return dict(room=np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float), rho=d['rho'] * float(o.pop('dens', 1)), mu=1., T=T, shapes=sh, q0=[*q0], told=r, pose=p, roll=rl, roll0=rl(0.))
def boxd(x, box, q): c, s = np.cos(q[2]), np.sin(q[2]); y = (x - q[:2]) @ np.array([[c, -s], [s, c]]); e = np.maximum(abs(y) - np.array(box) / 2, 0); return np.hypot(*e.T)
def gaps(d, n=2001):                            # least gap body to body, body to wall, and when
    p, _ = motion(d); B = d['bodies']; W, H = d['room']; a = np.linspace(0, 2 * np.pi, 721); o = {}
    for t in np.linspace(0, d['T'], n):
        q = p(t)
        for i, b in enumerate(B):
            pts = q[i, :2] + b['R'] * np.stack([np.cos(a), np.sin(a)], 1) if 'R' in b else q[i, :2] + (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.array(b['box']) / 2) @ np.array([[np.cos(q[i, 2]), np.sin(q[i, 2])], [-np.sin(q[i, 2]), np.cos(q[i, 2])]]); w = min(pts[:, 0].min(), W - pts[:, 0].max(), pts[:, 1].min(), H - pts[:, 1].max()); o[i, 'wall'] = min(o.get((i, 'wall'), (9, 0)), (w, t))
            for j in range(i):
                c = B[j]; g = np.hypot(*(q[i] - q[j])[:2]) - b['R'] - c['R'] if 'R' in b and 'R' in c else (boxd(q[j:j + 1, :2], b['box'], q[i])[0] - c['R'] if 'R' in c else boxd(q[i:i + 1, :2], c['box'], q[j])[0] - b['R']); o[i, j] = min(o.get((i, j), (9, 0)), (g, t))
    return o
