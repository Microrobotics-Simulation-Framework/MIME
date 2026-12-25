"""runs: python cases.py OUT.json CASE --pose N [--set a=b,c=d]"""
import numpy as np, json, argparse, copy
import cases25 as C, carry
def layer(nu=.3, Gs=10., per=16., U=2., V=1., ys=3., th=8., top=3., L=4, off=(.37, .21)):
    """fluid ys, neo-Hookean layer th, fluid top; bottom wall speed V + Re(U exp(i w t)), top wall V; exact: rho i w q = (m q')', m = mu or G / (i w)"""
    w = 2 * np.pi / per; Yt = ys + th + top; kf = np.sqrt(1j * w); ms = Gs / (1j * w); ks = np.sqrt(1j * w / ms); A, b = np.zeros((6, 6), complex), np.zeros(6, complex); e = lambda k, y: (np.exp(k * y), np.exp(-k * y))
    A[0, :2] = e(kf, 0); b[0] = U; A[1, 4:] = e(kf, Yt)
    for r, y, i, j, k1, k2, m1, m2 in ((2, ys, 0, 2, kf, ks, 1., ms), (4, ys + th, 2, 4, ks, kf, ms, 1.)): p, q = e(k1, y), e(k2, y); A[r, i:i + 2] = p; A[r, j:j + 2] = -np.array(q); A[r + 1, i:i + 2] = m1 * k1 * p[0], -m1 * k1 * p[1]; A[r + 1, j:j + 2] = -m2 * k2 * q[0], m2 * k2 * q[1]
    c = np.linalg.solve(A, b)
    def q(y): z = np.where(y < ys, 0, np.where(y < ys + th, 2, 4)); k = np.where(z == 2, ks, kf); return c[z] * np.exp(k * y) + c[z + 1] * np.exp(-k * y)
    oy = off[1]; box = C.box(off[0], off[0] + L, oy, oy + Yt, left='t', right='t'); body = C.soft(C.rectangle(1, th / 2, (off[0] + 2, oy + ys + th / 2)), nu, Gs)
    disp = lambda y, t: (q(y) * np.exp(1j * w * t) / (1j * w)).real; st = lambda x: np.stack([V + q(x[:, 1] - oy).real, 0 * x[:, 0]], 1)
    return dict(eq='ns', rho=1., box=box, bodies=[body], dt=per / 200, T=2 * per, layer=dict(L=L, y=(oy + ys, oy + ys + th), walls=lambda t: (V + (U * np.exp(1j * w * t)).real, V)), start=st, moved=lambda X: X + np.stack([disp(X[:, 1] - oy, 0.), 0 * X[:, 0]], 1), exact=[complex(q(np.array([y]))[0] / (1j * w)) for y in (ys, ys + th)], w=w, V=V)
def thrown(name):
    """T:key=value:...  a disc in a closed box: nu or (G, lam), rho (its density, fluid 1), V, W (start speed), Om (spin), E (start strain rate), wall=gap (radius 3 above the floor), T (time)"""
    p = dict(nu=.3, G=10., rho=1., V=2., W=1., Om=.3, E=.4, wall=0., T=2.); p.update({k: float(v) for k, v in (q.split('=') for q in name.split(':')[1:])}); lam = p.get('lam', 2 * p['G'] * p['nu'] / (1 - 2 * p['nu'])); w = p['wall']; R = 3. if w else 6.; c = np.array([0., 3. + w]) if w else np.array([-1., -.5]); b = dict(C.soft(C.disc(tuple(c), R), p['nu'], p['G'], p['rho']), lam=lam, R=R); bx = C.box(-10, 10, 0, 14) if w else C.box(-14, 14, -13, 13)
    def psi(x):
        r = x - c; d = np.maximum(C.piece_sd(b, x), 0); q = np.clip(d / 5, 0, 1); z = (1 - q ** 3 * (10 - 15 * q + 6 * q * q)) * (p['V'] * r[..., 1] - p['W'] * r[..., 0] - .5 * p['Om'] * (r ** 2).sum(-1) + p['E'] * r[..., 0] * r[..., 1])
        if w: y = np.maximum(x[..., 1], 0); s = y / (y + d + 1e-300); z = z * s * s * (3 - 2 * s)
        return z
    def start(x, e=1e-5): ex, ey = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + ey) - psi(x - ey)) / 2 / e, -(psi(x + ex) - psi(x - ex)) / 2 / e], -1)
    return dict(eq='ns', rho=1., box=bx, bodies=[b], dt=.04, T=p['T'], start=start)
def get(name):
    if name.startswith('layer'): return layer(V=0. if 'still' in name else 1.)
    if name.startswith('T'): return thrown(name)
    c = dict(C.CASES[name.split('+')[0]]); c['bodies'] = [dict(b) for b in c['bodies']]; c['bodies'][0]['R'] = 3. if 'S6g' in name else 6.; return c
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('case'); a.add_argument('--pose', type=int, default=0); a.add_argument('--set', default=''); z = a.parse_args(); kw = {}
    for q in z.set.split(','):
        if q: k, v = q.split('='); kw[k] = float(v) if v.replace('.', '').replace('e-', '').isdigit() else v
    c = get(z.case); pose = (0., 0., 0.) if 'layer' in c else C.poses('S6d.soft0.3' if z.case[0] == 'T' else z.case)[z.pose]
    if c['bodies'][0]['nu'] > .49 and 'own' not in kw: kw.setdefault('group', 1)
    r = carry.run(c, pose, **kw); r['case'] = z.case
    if 'layer' in c:
        t = np.arange(1, r['steps'] + 1) * r['dt']; n = int(round(2 * np.pi / c['w'] / r['dt'])); r['fit'] = []
        for k in (0, 1): y = np.array(r['x'])[-n:, k] - c['V'] * t[-n:]; A = np.stack([np.cos(c['w'] * t[-n:]), -np.sin(c['w'] * t[-n:]), 1 + 0 * t[-n:], t[-n:]], 1); s = np.linalg.lstsq(A, y, rcond=None)[0]; q = (s[0] + 1j * s[1]) / c['exact'][k]; r['fit'].append([abs(q) - 1, float(np.angle(q)), abs(c['exact'][k])])
        print('amplitude error, phase error (rad), exact amplitude', r['fit'])
    r['x0'] = None; json.dump(r, open(z.out, 'w')); print(r['stop'], r['steps'], r['seconds'], 's', r['peak_GB'], 'GB')
