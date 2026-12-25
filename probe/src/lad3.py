"""third set: where the error of a thin turning disc sits, and long level or slightly tilted flats with round ends.
python lad3.py OUT.jsonl disc RADIUS | flat GAP TILT | round"""
import sys, json, numpy as np, lad, lad2, model as M, cases25 as C, time
lad.RS['ref'] = (12.8, 1, 4, 'P')
def keep(name, g, rs, pose, **kw):
    z = {}; st = M.static
    def s2(*a, **k): z['z'] = st(*a, **k); return z['z']
    M.static = s2; r = lad.run(name, g, rs, pose, **kw); M.static = st; return r, z.get('z')
def polar(a, z, n=64):
    """velocity on a polar grid round the disc, turning motion"""
    c = np.array([.31, .17]); t = np.linspace(np.log(1.0005 * a), np.log(3.5), 220); th = np.arange(n) * 2 * np.pi / n; X = c + np.exp(t)[:, None, None] * np.stack([np.cos(th), np.sin(th)], -1); return t, z[0][2]['_u'](X.reshape(-1, 2)).reshape(len(t), n, 2)
def rings(a, t, v):
    """int |grad v|^2 in rings a 2^k .. a 2^(k+1)"""
    n = v.shape[1]; k = np.fft.fftfreq(n, 1 / n); d = np.fft.ifft(1j * k[None, :, None] * np.fft.fft(v, axis=1), axis=1).real; e = np.gradient(v, t, axis=0); q = ((d ** 2 + e ** 2).sum(-1).mean(1) * 2 * np.pi); b = np.floor((t - np.log(a)) / np.log(2)).astype(int); return np.bincount(b, q * np.gradient(t)).tolist()
old = lad.case; TILT = 0.
def case(name, g):
    if name == 'jb': return dict(old(name, g), pad=1)
    if name != 'sf': return old(name, g)
    a, t = .6, .4; e = TILT; u = np.array([np.cos(e), np.sin(e)]); c = np.array([0., -4 + g + t + a * np.sin(abs(e))]); n = np.array([-u[1], u[0]]); p, q = c - a * u, c + a * u
    sh = dict(face=1.6 * t, parts=[('l', *(p + t * n), *(q + t * n)), ('l', *(p - t * n), *(q - t * n)), ('a', *q, t, e - np.pi / 2, e + np.pi / 2, 1.), ('a', *p, t, e + np.pi / 2, e + 3 * np.pi / 2, 1.)])
    return dict(letter='S', eq='stokes', motions=dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, r={0: ((0, 0), 1)}), axes=((1, 0), (0, 1)), report='F, T', box=C.box(-4, 4, -4, 4), bodies=[C.rigid(C.stadium(a, t, tuple(c), e))], shapes=[sh, lad.walls()])
lad.case = case
if __name__ == '__main__':
    out, job = sys.argv[1:3]; P = lad2.RP
    def put(r): open(out, 'a').write(json.dumps(r) + '\n'); print({k: r.get(k) for k in ('case', 'g', 'rs', 'kw', 'tilt', 'leaves', 'levels', 'mark', 'stop_reached', 'wall', 'peak', 'rings', 'error', 'tb')}, np.diag(r['K']).tolist() if 'K' in r else '', flush=True)
    if job == 'disc':
        a = float(sys.argv[3])
        for i in (1, 2, 3):
            r, z = keep('rd', a, 'ref', P[i], beta=.5); t, u0 = polar(a, z); r['rings'] = rings(a, t, u0); put(r)
            for rs, kw in [('o0.8', {}), ('o1.6', {}), ('o3.2', {}), ('o0.8', dict(beta=.5)), ('o0.8', dict(beta=.25)), ('o1.6', dict(beta=.5)), ('o0.8', dict(h=.5)), ('o0.8', dict(h=.25)), ('o0.8', dict(h=.125)), ('o1.6', dict(h=.25))]:
                r, z = keep('rd', a, rs, (P[i][0], P[i][1], P[i][2]), **kw)
                if z: r['rings'] = rings(a, t, polar(a, z)[1] - u0)
                put(r)
    if job == 'flat':
        g, TILT = float(sys.argv[3]), float(sys.argv[4])
        for s in ('P4', 'P8', 'q16', 'S4', 'S8', 'S16', 'S32'):
            for i in range(5): r = lad.run('sf', g, s, P[i]); r['tilt'] = TILT; put(r)
    if job == 'round':
        for s in ('P4', 'S4', 'S8', 'S16'): r = lad.run('jb', .1, s, P[1]); put(r)
