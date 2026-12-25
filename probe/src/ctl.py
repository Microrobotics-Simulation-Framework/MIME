"""The older step rules (brig.py) with a meter: momentum and moment made by the skew transport, dt/2 int u div u (over the fluid), per step.
python ctl.py OUT key=value ..., ... (keys of brig.run)"""
import sys, json, gzip, numpy as np, brig
LOG = []
_v, _s = brig.R.val, brig.R.skew
def val(s, S, a): s._a = a; return _v(s, S, a)
def skew(s, S, c):
    G, W, X, a = S['G'], S['W'], S['X'], s._a; g = [[G[i][d] @ a for d in (0, 1)] for i in (0, 1)]; f = np.array([c[:, 0] * g[i][0] + c[:, 1] * g[i][1] for i in (0, 1)])    # c.grad u
    F = [-.5 * W @ f[0], -.5 * W @ f[1]]; r = X; cr = c[:, 0] * c[:, 1] - c[:, 1] * c[:, 0]
    F.append(-.5 * float(W @ (r[:, 0] * f[1] - r[:, 1] * f[0])) + .5 * float(W @ (0 * cr)))
    LOG.append([float(x) for x in F]); return _s(s, S, c)
brig.R.val, brig.R.skew = val, skew
_f = brig.R.solve
def first(R):
    from lm import vload
    def solve(s, S, load, c):
        brig.R.solve = _f; load = vload(S['E'], S['X'], S['W'], s.MX, S['pose'], R); return _f(s, S, load, c)
    brig.R.solve = solve
if __name__ == '__main__':
    out = []
    for z in ' '.join(sys.argv[2:]).split(','):
        kw = {}
        for q in z.split(): k, v = q.split('='); kw[k] = v if k in ('rule', 'body') else (int(v) if k in ('n', 'spt', 'log', 'steps', 'start', 'pin', 'foff', 'release', 'cost') else float(v))
        vo = kw.pop('vort', 0.); LOG.clear()
        if vo: first(vo)
        r = brig.run(**kw); q = brig.summ(r); k = max(1, len(LOG) // max(1, len(r['U']))); dt = 2 * np.pi / r['spt']; F = np.array(LOG)[::k][:len(r['U'])] * dt; r['F'] = F.tolist(); r['s'] = q; r['vort'] = vo
        ms = r['rhob'] * np.pi * r['a'] * r['b'] * max(r['V'], r['a']); q['false'] = float(np.abs(np.cumsum(F[:, :2], 0)).max() / ms); q['false1'] = float(np.abs(F[:, :2]).max() / ms); out.append(r)
        print(z, {k: (v if isinstance(v, int) else float('%.6g' % v)) for k, v in q.items()}, r['seconds'], 's', r.get('stopped', ''), flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(out, f)
