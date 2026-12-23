"""is the matrix of an S4 run positive definite?  H = A + r B'(I + r C)^-1 B of the run's own dt, factorised from its rows (front.py); a factor with positive pivots shows it.  python spdshow.py OUT --part i/n"""
import argparse, json, sys, numpy as np, time
import cases25 as C, soft, records, model as M, space as Sp
from front import cell_elements, cell_centres
from solve import System
def least(case, pose, dt, **kw):
    opt = {**soft.OPT, **kw}; s, g, tr, o = soft.setup(case, pose, opt); N = len(o.W); mat = o.mat; n = 2 * tr.n + o.nU; rho = np.full(N, float(case.get('rho', 1.))); mu = np.full(N, 1.); Gs, ci = np.zeros(N), np.zeros(N)
    for b in s.soft: m = mat == b; rho[m], Gs[m], l = soft.laws(case, case['bodies'][b]); mu[m] = 0; ci[m] = 1 / l
    el = cell_elements(o, rho / dt, M.dev(mu + Gs * dt)); B, mm = o.rows(np.where(mat < 0, 0, mat + 1)); fr = np.ones(n, bool); fr[-o.nU:] = False; S = System(None, B, mm, o.rcomp(ci / dt), free=fr, rows=el); S.xr = cell_centres(tr, o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[o.r[0]]][np.unique(o.r[1], return_index=True)[1]]); S.spd(np.zeros(B.shape[0]), np.zeros(n), np.ones(n), r=opt['r'], stop=1e-3, rows=el); return float(S.least), len(S.i)
if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('out'); a.add_argument('--part', default='0/1'); a.add_argument('--only', default=''); a = a.parse_args(); i, n = map(int, a.part.split('/')); T = [(k, p, q) for k, c in C.CASES.items() if c['letter'] == 'S4' and (not a.only or k in a.only.split(',')) for p, q in records.poselist(k, ['public', 'named'], {})]
    for k, p, q in T[i::n]: t = time.time(); l, u = least(C.CASES[k], q, .025); open(a.out, 'a').write(json.dumps([dict(case=k, pose_name=p, least=l, unknowns=u, dt=.025, set={})]) + '\n'); print(k, p, '%.1e' % l, u, round(time.time() - t), flush=True)
