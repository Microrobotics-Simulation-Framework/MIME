"""Jumps: after some steps of a march, the ball's end place is moved in fine lines over the SAME old flow; the friction solve is done anew at every place. The finder walks a line, halves where the step isn't smooth, down to tol.
python jump.py '{march..., "steps":20, "upto":6, "lines":[[sx,sy,sz,start,length],...], "M":24}' out.json"""
import sys, json, time, numpy as np, io, contextlib
import m3
from m3 import March, Chol, V
def finder(f, S, M=24, tol=1e-4, keep=1):
    """R10JU3's: least fifth difference over the windows that hold a step; the smooth curve carried on is taken away before halving"""
    s = np.linspace(0, S, M + 1); F = np.array([f(x) for x in s]); bar = set(); out = []; h = S / M
    def stat(): G = abs(np.diff(F, 5, axis=0)).max(1) / 10; T = np.array([G[max(i - 4, 0):min(i, M - 5) + 1].min() for i in range(M)]); T[list(bar)] = 0; return T
    for _ in range(keep):
        T = stat(); i = int(T.argmax())
        ix = range(i - 4, i + 1) if i >= 4 else range(i + 1, i + 6); C = lambda x: sum(F[k] * np.prod([(x - s[j]) / (s[k] - s[j]) for j in ix if j != k]) for k in ix)
        g = lambda x: f(x) - C(x); a, b = s[i], s[i + 1]; fa, fb = g(a), g(b); bar.add(i)
        while b - a > tol * S:
            m = (a + b) / 2; fm = g(m)
            if abs(fm - fa).max() > abs(fb - fm).max(): b, fb = m, fm
            else: a, fa = m, fm
        e = b - a; s1 = max(abs(g(max(a - e, 0)) - fa).max(), abs(g(min(b + e, S)) - fb).max()); out.append((float(a), float(max(abs(fb - fa).max() - s1, 0.))))
    return sorted(out, key=lambda z: -z[1]), float(stat().max()), F
def main(p, save):
    t0 = time.time(); q = {k: v for k, v in p.items() if k not in ('lines', 'upto', 'M', 'plant')}; k = p['upto']; q.update(steps=k + 1, dump=k, dump_to='dump.npz', keep=None); rows = m3.run(q); z = np.load('dump.npz'); b1, r1 = z['b1'], z['r1']; S = March(dict(q, **({'plant': p['plant']} if 'plant' in p else {}))); dt = p['dt']; t = (k + 1) * dt; n, nf = S.n, S.nf
    print('march done %.0f s' % (time.time() - t0), flush=True); eps = p.get('eps', 1e-7); A = S.sums(0., 'MK'); dM, dK = A['M'].d.copy(), A['K'].d.copy(); med = np.median(dM[:nf]); dM[dM < 1e-9 * med] = med * 1e-3; dM[nf:] = 0; dK[:nf] = np.maximum(dK[:nf], 1e-3 * np.median(dK[:nf])); dK[nf:] = 0
    Vb = np.concatenate([np.concatenate([S.d[i] * V(t), np.zeros(3)]) for i in range(S.nb)]); cnt = [0]
    def force(s):
        S.slide = float(s); A = S.sums(t, 'MK'); M1, K1 = A['M'], A['K']; M1.d += eps * dM; K1.d += eps * dK; C = Chol([(1., M1), (dt, K1)], nf); Cs = lambda x: M1 @ x + dt * (K1 @ x); x1 = np.zeros(n); x1[nf:] = Vb; m1 = M1 @ b1
        for _ in range(2): x1[:nf] += C((m1 - Cs(x1))[:nf])
        C.free(); cnt[0] += 1; return (r1 + (Cs(x1) - m1)[nf:]) / dt
    scale = np.abs(np.array(rows[-1]['F'])).max(); res = []; S.sdir = np.zeros((S.nb, 3)); print('at the march\'s own place: off by %.1e of the force' % (abs(force(0.) - rows[-1]['F']).max() / scale), flush=True)
    for sx, sy, sz, a, L in p['lines']:
        d = np.zeros((S.nb, 3)); d[0] = [sx, sy, sz]; d[0] /= np.linalg.norm(d[0]); S.sdir = d; J, seen, F = finder(lambda s: force(a + s) / scale, L, p.get('M', 24)); res.append(dict(line=[sx, sy, sz, a, L], jumps=J, seen=seen, F=F.tolist())); print('line', [sx, sy, sz, a, L], 'biggest jump %.1e of the force at %.6f; finer than %.1e not seen; %d solves, %.0f s' % (J[0][1], J[0][0] + a, seen, cnt[0], time.time() - t0), flush=True)
        json.dump(dict(p, scale=scale, res=res), open(save, 'w'))
if __name__ == '__main__': main(json.loads(sys.argv[1]), sys.argv[2])
