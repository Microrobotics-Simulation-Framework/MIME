"""go.py SCENE key=value: marches. Scenes: strand (R .05 past R 1, least gap g), pair (sheet), three, floor"""
import sys, json, os, time, resource, numpy as np, multi as m
from multi import Many, Disc, march, rot
def ramp(t, tr=.25): z = min(max(t / tr, 0.), 1.); return (tr * (z**3 - z**4 / 2) if t < tr else tr / 2 + t - tr), z * z * (3 - 2 * z)
def scene(name, o):
    f = lambda k, d: float(o.pop(k, d)); H = f('H', .25); lay = f('lay', 3 * H); B = min(2 * H, lay); h0, g_ = f('h0', .015), f('g', .4); lev = f('lev', H / .25)
    disc = lambda R: Disc(R, lay, B, H, h0=min(h0, .3 * R), g=g_, lev=lev)
    if name == 'strand': R, g = f('rb', .05), f('gap', .01); L = (4, 5.5); bod = [disc(1.), disc(R)]; q0 = np.array([[2, 1.75, 0], [2 + f('q', -.9), 2.75 + g + R, 0]]); way = np.array([[0, 0, 0], [1., 0, 0]]); rho, T = 64, 2.
    elif name == 'pair': L = (8, 6); R = .8; bod = [disc(R), disc(R)]; n, t = np.array([-1., 1]) / 2**.5, np.array([1., 1]) / 2**.5; G = .001 * R; c = np.array([4.15, 3.05]) - n * (R + G / 2) * .75; q0 = np.array([np.r_[c, 0], np.r_[c + n * (2 * R + G) + t * f('q', -.4), 0]]); way = np.array([[0, 0, 0], [*t, 0]]); rho, T = 100, .9
    elif name == 'three': R, g = f('rb', .05), f('gap', .01); L = (4, 5.5); bod = [disc(1.), disc(1.), disc(R)]; y0 = 2.75 - 1 - g - R; q0 = np.array([[2, y0 - .25, 0], [2, y0 - .25 + 2 + 2 * g + 2 * R, 0], [2 + f('q', -.9), y0 - .25 + 1 + g + R, 0]]); L = (4, 6); q0[:, 1] += .5; way = np.array([[0, 0, 0], [0, 0, 0], [1., 0, 0]]); rho, T = 64, 2.
    elif name == 'floor': L = (8, 6); R = .8; bod = [disc(R)]; q0 = np.array([[3.65, R + f('gap', .02), 0]]); way = np.array([[1., 0, f('roll', 0)]]); rho, T = 100, 1.
    s = Many(L, H, bod, rho=float(o.pop('rho', rho)), rb=0., **{k: (int if k in ('gt', 'gs', 'gr') else float)(o.pop(k)) for k in ('gt', 'gs', 'gr', 'tau', 'chi0', 'Lw') if k in o})
    return s, (lambda t: q0 + ramp(t)[0] * way), (lambda t: ramp(t)[1] * way), float(o.pop('T', T))
if __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[2:]); tag = o.pop('out', '-'.join(sys.argv[1:]).replace('=', '')); dt = float(o.pop('dt', .05)); fault = o.pop('fault', None); m.HDEG = int(o.pop('deg', 3)); m.KF = int(o.pop('KF', 11)); s, pose, rate, T = scene(sys.argv[1], o); assert not o, o; os.makedirs('out', exist_ok=True); t0 = time.time(); R = []
    def say(r):
        R.append({k: np.asarray(v).tolist() for k, v in r.items()}); print('%.4f' % r['t'], 'F', ' '.join('%.4g' % v for v in r['F'].ravel()), '| E %.5g W %.3g D %.3g l1 %.2g l2 %.2g false %.1e book %.0e n %d +%d -%d pts %d' % tuple(r[k] for k in 'E W D loss1 loss2 false book n born dropped pts'.split()), flush=True); json.dump(R, open('out/%s.json' % tag, 'w'))
    O = march(s, dt, T, pose, rate, fault=fault, say=say); W = sum(abs(r['W']) for r in O); print('worst false %.2e, book %.1e of the work a mean step; per point %d; sec %.0f GB %.2f' % (max(r['false'] for r in O) / W * len(O), max(abs(r['book']) for r in O) / W * len(O), s.per_point, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
