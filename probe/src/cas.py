"""Case data shared by the second method (fit.py) and the driver of the tested code (drv.py): shapes in a local frame (s, t), the smooth map to the box, stiffness, loads, start flow, end marks. cases.json holds the numbers."""
import json, os, numpy as np
import shapes as sh
def smooth(q): q = np.clip(q, 0, 1); return 1 - q ** 3 * (10 - 15 * q + 6 * q * q)
def corner(B):
    "L and cross: (width, centroid offset)"
    a = B['a']; d = B['w'] * a; return d, (a * a + a * d - d * d) / (2 * (2 * a - d)) if B['kind'] == 'L' else 0.
def case(name, file=None):
    C = dict(json.load(open(file or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases.json')))[name]) if isinstance(name, str) else dict(name); C.setdefault('rhof', 1.); C['c'] = C['L'] / 2 + np.array([.03, -.03]); xm, ym, R = [], [], 0.
    for B in C['bodies']:
        o = np.array(B.setdefault('at', [0., 0.]), float); a, b, w = B['a'], B.get('b', B['a']), B.get('w', 0.); k = B['kind']
        if k in ('strip', 'tail', 'joint', 'block'): xm += [o[0] - a, o[0] + a] + ([o[0] - w] if k in ('tail', 'joint') else []) + ([o[0] + w] if k == 'joint' else []); ym += [o[1] - b, o[1] + b]; R = max(R, np.hypot(abs(o[0]) + a, abs(o[1]) + b + abs(B.get('curve', 0.))))
        elif k == 'L': d, c = corner(B); xm += [-c, d - c, a - c]; ym += [-c, d - c, a - c]; R = max(R, np.hypot(c, a - c))
        elif k == 'cross': d, c = corner(B); xm += [-a, -d, d, a]; ym += [-a, -d, d, a]; R = max(R, np.hypot(a, d))
    u = lambda z: [q for i, q in enumerate(sorted(z)) if i == 0 or q - sorted(z)[i - 1] > 1e-9]; C['marks'] = u(xm), u(ym); C['R'] = R; th_ = min(min(np.diff(m)) if len(m) > 1 else 1e9 for m in C['marks']); C.setdefault('d0', min(.3 * th_, .06)); C.setdefault('cap', .32 * C['L'] / 12 + .03); return C
def place(C, S):
    "local places -> places in the box: taper and curve of a strip, then a turn by th inside radius R, dying out before the walls"
    S = S.copy(); r = np.hypot(*S.T); r0, r1 = 1.02 * C['R'], .985 * (C['L'] / 2 - .03); f = smooth((r - r0) / (r1 - r0)); B = C['bodies'][0]; a, b = B['a'], B.get('b', B['a']); x, y = S.T
    if B.get('taper') or B.get('curve'):
        ux = np.maximum(abs(x) - a, 0); uy = np.maximum(abs(y) - b, 0); m = np.where(uy > 0, np.sign(y) * b * np.exp(-uy), y); g = np.where(ux > 0, np.sign(x) * np.exp(-2 * ux), x / a); e = np.where(ux > 0, np.exp(-2 * ux), (x / a) ** 2) * np.exp(-uy); y = y + f * (B.get('taper', 0.) * g * m + B.get('curve', 0.) * e)
    q = C['th'] * f; c, s = np.cos(q), np.sin(q); return C['c'] + np.stack([c * x - s * y, s * x + c * y], 1)
def tag(C, m):
    "-1 fluid, else the body's number"
    t = np.full(len(m), -1)
    for i, B in enumerate(C['bodies']):
        x, y = (m - B['at']).T; a, b = B['a'], B.get('b', 0)
        if B['kind'] == 'L': d, c = corner(B); k = (x > -c) & (y > -c) & (((x < a - c) & (y < d - c)) | ((x < d - c) & (y < a - c)))
        elif B['kind'] == 'cross': d, _ = corner(B); k = ((abs(x) < a) & (abs(y) < d)) | ((abs(x) < d) & (abs(y) < a))
        else: k = (abs(x) < a) & (abs(y) < b)
        t[k] = i
    return t
def stiff(C, i, m):
    "1: near end's stiff part, 2: far end's, 0: soft"
    B = C['bodies'][i]; x = m[:, 0] - B['at'][0]; w = B.get('w', 0.); return np.where((x < -w) & (B['kind'] in ('tail', 'joint')), 1, np.where((x > w) & (B['kind'] == 'joint'), 2, 0))
def moduli(C, i, m): B = C['bodies'][i]; G = B['G'] / B.get('soft', 1.) * np.where(stiff(C, i, m) > 0, B.get('ratio', 1.), 1.); return G, B['bulk'] * G
def ends(C, i, m):
    B = C['bodies'][i]; x, y = (m - B['at']).T
    if B['kind'] in ('L', 'cross'): d, c = corner(B); return np.stack([y > d - c, x > d - c], 1)
    w = B.get('w', B['a'] / 4); return np.stack([x < -w, x > w], 1)
def load(C, i, S):
    "pull a mass at unit beat"
    B = C['bodies'][i]; n = np.array([-np.sin(C['th']), np.cos(C['th'])]); x = S[:, 0] - B['at'][0]; a = np.tile(np.array(B.get('A', [0., 0.])), (len(S), 1)); a = a + B.get('g', 0.) * ((abs(x) - B['a'] / 2))[:, None] * n
    if B.get('head'): a = a + B['head'] * (x < -B['w'])[:, None] * n
    return a
def beat(B, t): return np.sin(2 * np.pi * t / B['per']) if B.get('per') else 1.
def start(C): return sh.field([(C['c'], *C.get('V', [0., 0.]), C['Om'], C['R'] + C.get('pad', .2), C['L'] / 2 - .05 - C['R'] - C.get('pad', .2))])
