"""harness: static solves of a squeezed film with the code beside it (unchanged).
python film.py OUT.jsonl SET I N   runs jobs I, I + N, ... of a set of jobs.py (each line written as it ends)"""
import sys, json, time, traceback, numpy as np, ndjobs as jobs, model as M, space as SP, cases25 as C
import exact
WAY = dict(P=(0, 0, 0), W=(4, 3, 1), K=(0, 0, 0), N=(0, 0, 0)); SET = dict(P=('B0', 1), W=('B0', 1), K=('K', 0), N=('B0', 0))
wm = dict(slide={0: ((1, 0), 0)}, squeeze={0: ((0, 1), 0)}, rotate={0: ((0, 0), 1)})
def case(kind, g):
    B = C.disc((0, 6. + g), 6.) if kind == 'cyl' else C.stadium(4., 1., (0, 1. + g))
    return dict(letter='N', eq='stokes', motions=wm, axes=((1, 0), (0, 1)), report='F, T', box=C.box(-18, 18, 0, 24), bodies=[C.rigid(B)])
def gap_at(kind, g, x): return g + 6 - np.sqrt(36 - x * x) if kind == 'cyl' else (g if x <= 4 else g + 1 - np.sqrt(1 - (x - 4) ** 2))
def cut_flux(u, kind, g, x0):
    """flow through the two film cuts x = +-x0 against the swept 2 x0 (relative)"""
    t, w = np.polynomial.legendre.leggauss(16); n = 64; H = gap_at(kind, g, x0); y = ((np.arange(n)[:, None] + .5 * (t + 1)) / n).ravel() * H; W = np.tile(w / 2 / n, n) * H; q = [float(W @ u(np.stack([np.full(len(y), s * x0), y], 1))[:, 0]) for s in (1, -1)]
    return float(-(q[0] - q[1]) / (2 * x0) - 1)
def throat(tr, f, g):
    X = f.X(np.array([[1e-9, g / 2]])); return float(tr.h / 2. ** tr.lev[tr.locate(X)[0]])
CELLS = M.Scene.cells
def run(j):
    n = j.get('pad', 0); M.Scene.cells = (lambda s, body=None, box=None, ext=None: CELLS(s, body, box, (s.lo - n, s.hi + n))) if n else CELLS      # one more lattice cell on every side, by the code's own argument
    kind, g, pose, arm, kw = j['kind'], j['gap'], j['pose'], j['arm'], dict(j['kw']); SP.LIFT = float(j.get('lift', 0.)); SP.PLANT = float(j.get('plant', 1.)); SP.WAY = WAY[arm]; SP.ARM, SP.ZERO = SET[arm]; t = time.time(); r = dict(j)
    try:
        c = case(kind, g); R, z = M.static(c, tuple(pose), **{'lu': 1, **kw}); s, tr = z['scene'], z['tree']; K, L = np.zeros((3, 3)), np.zeros((3, 3))
        for i, q in enumerate(R): K[:, i] = [*q['F'], q['T']]; L[:, i] = [*q['F_lu'], q['T_lu']] if 'F_lu' in q else np.nan
        q = R[1]; F0 = exact.cyl(g) if kind == 'cyl' else exact.flat(g); v = z['Br'].tocsr()[0::3] @ z['sols'][''][0]; vl = z['Br'].tocsr()[0::3] @ z['sols'].get('_lu', z['sols'][''])[0]; Lb = 6. if kind == 'cyl' else 5.
        area = 36 * 24 - (np.pi * 36 if kind == 'cyl' else 16 + np.pi); D = np.sqrt(6 * g) if kind == 'cyl' else 2.
        r.update(F=-K[1, 1], F_lu=-L[1, 1], F0=F0, err=-K[1, 1] / F0 - 1, err_lu=-L[1, 1] / F0 - 1, slide=-K[0, 0], rotate=-K[2, 2], slide_lu=-L[0, 0], rotate_lu=-L[2, 2], sym=float(abs(K - K.T).max() / abs(K).max()), energy=max(abs(a['dissipation'] / a['power'] - 1) for a in R),
                 vol_leaf=float(abs(v[:, 1]).max() / (2 * Lb)), vol_sum=float(v[:, 1].sum() / (2 * Lb)), vol_leaf_lu=float(abs(vl[:, 1]).max() / (2 * Lb)), vol_cut=[cut_flux(q['_u'], kind, g, x) for x in ((.5 * D, D, 3 * D) if kind == 'cyl' else (1., 2., 3.9))], area=q['area'] / area - 1,
                 leaf=throat(tr, s.f, g), leaves=int(len(tr.lev)), **{k: q[k] for k in ('levels', 'unknowns', 'rows', 'iters', 'stop_reached', 'least_pivot', 'capped', 'capped_levels', 'boxed', 'bits', 'odd', 'badbox', 'row_least', 'xmax', 'peak_GB', 'seconds')}, tiny=q['tinies'][0])
    except Exception as e: r.update(error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-500:])
    r['wall'] = round(time.time() - t, 1); return r
if __name__ == '__main__':
    out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in jobs.SETS[name]()[i::n]:
        r = run(j); open(out, 'a').write(json.dumps(r) + '\n')
        print(*[('%.4g' % r[k] if isinstance(r.get(k), float) else r.get(k)) for k in ('tag', 'kind', 'gap', 'pose', 'arm', 'err', 'err_lu', 'iters', 'stop_reached', 'least_pivot', 'vol_leaf', 'vol_cut', 'area', 'levels', 'leaves', 'peak_GB', 'wall', 'error')], flush=True)
