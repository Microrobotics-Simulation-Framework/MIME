"""one dense step with told speeds: python step.py OUT MODE A SEED,..   MODE true: the old flow is the body's own flow one step before; still: at rest
truth: fitted mesh with two-sided energies (another seat's code); frozen second form at cells 1, 1/2; own form at cells 1, 1/2"""
import sys, json, time, math, traceback, numpy as np, mscene as ms, encl, wscn
import os, importlib
lean = importlib.import_module(os.environ.get('LEAN', 'lean'))
from mscene import rot, mat, scene, PLAIN
def make(seed, A, true):
    r = np.random.default_rng([seed, 77]); u = lambda a, b: float(r.uniform(a, b)); lg = lambda a, b: float(a*(b/a)**r.random()); x = u(1.8, 4.2); kw = dict(th=u(-.7, .7), sh=(u(.4, 1.6), u(.4, 1.6)))
    P = [lambda: rot(ms.bar(0, 0, u(1., 1.6), lg(.03, .1)), u(-.6, .6)), lambda: rot(ms.bar(0, 0, u(1., 1.7), u(.3, .8)), u(-.6, .6)), lambda: wscn.hull(r, 3+seed//3 % 2, .8, .55)][seed % 3](); P = wscn.low(P, x, lg(.03, .5)); t = u(0, 6.28); g = [math.cos(t), math.sin(t), u(-1, 1)]
    k = dict(given=[g], noload=True, a=A, **kw); return scene('s', PLAIN, [(P, mat(None))], **k), scene('s', PLAIN, [(P-np.array(g[:2])*min(.03, 1/A), mat(None))], **k) if true else None
def lean_step(sc, h, w, **k):
    B = [np.array(b['poly']) for b in sc['bodies']]; s = lean.Space([np.array(sc['room'])]+B, [ms.cen(b) for b in B], (.37, .21), h, sc['a'], w=w, **k); q = np.concatenate(sc['given']); C, F = s.solve(q, 1.); return dict(F=F.ravel().tolist(), unit=np.diag(s.R()).tolist(), n=s.n, nnz=s.nnz, pts=s.npt)
if __name__ == '__main__':
    mode, A = sys.argv[2], float(sys.argv[3])
    for seed in map(int, sys.argv[4].split(',')):
        d = dict(seed=seed, a=A, mode=mode)
        try:
            sc, s0 = make(seed, A, mode == 'true'); d['gap'] = float(ms.segd(np.array(sc['bodies'][0]['poly']), np.array(sc['room'])).min()); t = time.time(); w = None
            if s0: e0 = encl.Enc(s0, 1.5, units=False); e0.above(); w = lambda X: e0.flow(X)[0]
            z0 = w or (lambda X: np.zeros((len(X), 2)))
            for h in (1., .5): d['L%g' % h] = lean_step(sc, h, w); print(seed, h, d['L%g' % h], round(time.time()-t), flush=True)
            if 'pts' in sys.argv: d['L1p'] = lean_step(sc, 1., w, nq=16)
            e = encl.Enc(sc, 2. if A > 1e3 else 1., old=w, nq=12 if w else 6).run(); d['T'] = e.F.tolist(); d['lohi'] = [float(e.Eup[-4, -4] if 0 else e.Eup[e.m, e.m]), float(e.Elo[e.m, e.m])]; print('truth', d['T'], d['lohi'], round(time.time()-t), flush=True)
            if 'noz' in sys.argv: Zh = ()
            else: import atk; Zh = (2., 1., .5)
            for h in Zh:
                try: z = atk.form_step(sc, h, z0); d['Z%g' % h] = z
                except Exception as x: d['Z%g' % h] = dict(cannot=repr(x)[-200:])
        except Exception: d['crash'] = traceback.format_exc()[-600:]
        open(sys.argv[1], 'a').write(json.dumps(d)+'\n'); print(json.dumps(d), round(time.time()-t), flush=True)
