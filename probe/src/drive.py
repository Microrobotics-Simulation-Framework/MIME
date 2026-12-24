"""NATT's harness: one static solve of the rig (run25's code path, unchanged) for a case 'cyl@GAP' or 'flat@GAP', and the rig's own placement read beside it.
python drive.py OUT.jsonl TAG CASE OX OY ANGLE [name=value ...] [solve=0]"""
import sys, json, time, numpy as np, natt_cases as NC, model as M, place as Pl
def placement(case, pose, opt, pts):
    s = M.Scene(case, pose, opt); P, own = [], []
    for b, B in enumerate(s.body):
        for q in B['curves']: P.append(q); own += [b] * len(q)
    for q, v in s.box: P.append(q[v]); own += [len(s.body)] * int(v.sum())
    q = opt['scale']; w = Pl.Wanted(np.concatenate(P), np.array(own), opt['h'], int(opt['K_max']), rho=opt['rho'] / q, gamma=opt['gamma'] / q, kappa=opt['kappa'] / q, beta=opt['beta'] * q); i0 = np.floor(s.lo / opt['h'] - 1e-9).astype(int); i1 = np.ceil(s.hi / opt['h'] + 1e-9).astype(int); Cc = w.cells(i0, *(i1 - i0)); leaf = []
    for p in pts:
        x = s.f.X(p); H = None
        for k in range(len(Cc) - 1, -1, -1):
            Hk = opt['h'] / 2 ** k; i = np.floor(x / Hk).astype(int)
            if ((Cc[k] == i).all(1)).any(): H = Hk; break
        leaf.append(H)
    n = sum(len(c) - (len(Cc[k + 1]) // 4 if k + 1 < len(Cc) else 0) for k, c in enumerate(Cc)); f = w.g < 1e9
    return dict(least_s=float(w.s.min()), s_throat=float(w.s[np.argmin(w.g)]), g_min=float(w.g.min()), levels=len(Cc) - 1, leaf=leaf, leaves=int(n), finest=int(len(Cc[-1])), capped=w.stop['cells'], capped_levels=w.stop['levels'], samples=int(len(w.s)))
if __name__ == '__main__':
    out, tag, cid = sys.argv[1:4]; pose = tuple(float(z) for z in sys.argv[4:7]); kw = {z.split('=')[0]: float(z.split('=')[1]) for z in sys.argv[7:]}; solve = kw.pop('solve', 1); case = NC.get(cid); g = float(cid.split('@')[1]); opt = {**M.OPT, **kw}; t = time.time()
    pts = [(0., g / 2)] if cid.startswith('cyl') else [(x, g / 2) for x in (0., 2., 3., 3.5, 3.9, 4.)]; r = dict(tag=tag, case=cid, gap=g, pose=pose, set=kw, place=placement(case, pose, opt, pts)); r['place']['ratio'] = [None if l is None else l / g for l in r['place']['leaf']]
    if solve:
        try:
            R, _ = M.static(case, pose, **kw); K = np.zeros((3, 3))
            for j, q in enumerate(R): K[:, j] = [*q['F'], q['T']]                                         # columns: slide, squeeze, rotate; rows Fx, Fy, T
            sq = R[1]; r.update(F_squeeze=float(sq['F'][1]), K=K.tolist(), sym=float(abs(K - K.T).max() / abs(K).max()), levels=sq['levels'], unknowns=sq['unknowns'], rows=sq['rows'], cells=sq['cells'], capped=sq['capped'], capped_levels=sq['capped_levels'], iters=sq.get('iters'), stop_reached=sq.get('stop_reached'), least_pivot=sq.get('least_pivot'), dissipation=[q.get('dissipation') for q in R], power=[q.get('power') for q in R], area=sq['area'], peak_GB=sq['peak_GB'], seconds=sq['seconds'])
        except Exception as e:
            import traceback; r['error'] = repr(e)[:300]; r['tb'] = traceback.format_exc()[-500:]
    r['wall'] = round(time.time() - t, 1); open(out, 'a').write(json.dumps(r) + '\n'); print(json.dumps({k: v for k, v in r.items() if k not in ('K', 'cells', 'tb')}))
