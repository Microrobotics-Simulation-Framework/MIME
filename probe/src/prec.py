"""prec.py: the loop with the stored patch blocks changed after set-up: rounded to single, or multiplied by a near-identity (same span). Numbers only."""
import sys, json, runpy, numpy as np
import poses, mg, casetab, core, sysb, twist, mot, direct
c = casetab.CASES['n5']; OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR)
sys.argv = ['run3.py', '0', '1', '--h', '2', '--m', '2', '--ecc', '3.9', '--do', 'none', '--out', 'out/prec_first.json']
g = runpy.run_path('run3.py', run_name='__main__'); M, F, G, D0, B, bcg, start, true_, pj, E = (g[k] for k in ('M', 'F', 'G', 'D0', 'B', 'bcg', 'start', 'true', 'pj', 'E'))
keep = [np.array(l.pack[3]) for l in M.lev]; nr = np.linalg.norm; out = {}
def run(name):
    h = []
    def cb(k, U, p):
        h.append([float((nr(pj(B @ U) - G, axis=0) / nr(G, axis=0)).max()), float(np.max(true_(U, p, F, G)))]); cb.U = U; return h[-1][1] < 1e-12
    try: bcg(F, start(G), 40, 1e-14, True, cb); fail = None
    except Exception as e: fail = str(e)[:100]
    h = np.array(h); Em = E(cb.U); Em = (Em + Em.T) / 2; stop = np.flatnonzero(h[:, 1] < 1e-8); out[name] = dict(rows_worst=float(h[:, 0].max()), rows_last=float(h[-1, 0]), stop=int(stop[0]) if len(stop) else None, whole_least=float(h[:, 1].min()), steps=len(h) - 1, fail=fail, D=Em.tolist()); print(name, {k: v for k, v in out[name].items() if k != 'D'}, flush=True)
def setY(f):
    rng = np.random.default_rng(3)
    for l, y0 in zip(M.lev, keep):
        pp, yp, qq = l.pack[0], l.pack[2], l.pack[8]; y = y0.copy()
        for p in range(len(qq)):
            n = pp[p + 1] - pp[p]; Y = y0[yp[p]:yp[p + 1]].reshape(n, qq[p]); y[yp[p]:yp[p + 1]] = f(Y, rng).ravel()
        l.pack[3][:] = y
run('base')
setY(lambda Y, r: Y.astype(np.float32).astype(float)); run('single')
setY(lambda Y, r: Y @ (np.eye(Y.shape[1]) + 1e-7 * r.standard_normal((Y.shape[1], Y.shape[1])))); run('inner7')
setY(lambda Y, r: Y @ (np.eye(Y.shape[1]) + 0.1 * r.standard_normal((Y.shape[1], Y.shape[1])) / np.sqrt(Y.shape[1]))); run('inner1')
setY(lambda Y, r: Y * (1 + 1e-3 * r.standard_normal(Y.shape))); run('planted')
setY(lambda Y, r: Y); run('base_again')
D0_ = np.array(out['base']['D'])
for k, v in out.items(): v['drag_vs_base'] = float(nr(np.array(v.pop('D')) - D0_) / nr(D0_))
json.dump(out, open('out/prec.json', 'w'), indent=0); print({k: v['drag_vs_base'] for k, v in out.items()})
