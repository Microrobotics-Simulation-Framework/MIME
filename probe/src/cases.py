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
def get(name):
    if name.startswith('layer'): return layer(V=0. if 'still' in name else 1.)
    c = dict(C.CASES[name.split('+')[0]]); c['bodies'] = [dict(b) for b in c['bodies']]; c['bodies'][0]['R'] = 3. if 'S6g' in name else 6.; return c
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('case'); a.add_argument('--pose', type=int, default=0); a.add_argument('--set', default=''); z = a.parse_args(); kw = {}
    for q in z.set.split(','):
        if q: k, v = q.split('='); kw[k] = float(v) if v.replace('.', '').replace('e-', '').isdigit() else v
    c = get(z.case)
    if 'nu' in kw: nu = kw.pop('nu'); c['bodies'][0].update(nu=nu, lam=2 * c['bodies'][0]['G'] * nu / (1 - 2 * nu))
    pose = (0., 0., 0.) if 'layer' in c else C.poses(z.case)[z.pose]
    if c['bodies'][0]['nu'] > .49: kw.setdefault('group', 1)
    r = carry.run(c, pose, **kw); r['case'] = z.case
    if 'layer' in c:
        t = np.arange(1, r['steps'] + 1) * r['dt']; n = int(round(2 * np.pi / c['w'] / r['dt'])); r['fit'] = []
        for k in (0, 1): y = np.array(r['x'])[-n:, k] - c['V'] * t[-n:]; A = np.stack([np.cos(c['w'] * t[-n:]), -np.sin(c['w'] * t[-n:]), 1 + 0 * t[-n:], t[-n:]], 1); s = np.linalg.lstsq(A, y, rcond=None)[0]; q = (s[0] + 1j * s[1]) / c['exact'][k]; r['fit'].append([abs(q) - 1, float(np.angle(q)), abs(c['exact'][k])])
        print('amplitude error, phase error (rad), exact amplitude', r['fit'])
    json.dump(r, open(z.out, 'w')); print(r['stop'], r['steps'], r['seconds'], 's', r['peak_GB'], 'GB')
