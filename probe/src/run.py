"""python run.py OUT kind:where l,l,... [forms]  -> one json line a pose and form"""
import json, sys, time
import numpy as np
import bf, sv
from t2d import pose, System


def rest(kind, wh, l, form, datas=('flux', 'load', 'white'), arms=('tree', 'graph', 'gf'), extra=()):
    b, regs, line, gaps = pose(kind, l, wh)
    sy = System(bf.Mesh(8, 8, regs), b, {'none': 'none', 'bw': 'BW'}[form], line)
    return solve(sy, dict(kind=kind, where=wh, l=l, form=form), datas, arms, extra)


def solve(sy, o, datas, arms, extra=()):
    pr = sv.Problem(sy); lab = pr.lab
    o.update(n=sy.n, leaves=sy.nl, sets=int(pr.ns), wl=float(min(sy.wl)), amin=float(sy.area.min()))
    G = sv.Graph(sy, pr.Bs, pr.rs)
    o.update(condS=G.cond, piv=G.piv, fail=G.fail, gnum=G.numbers())
    M = dict(graph=G)
    if sy.bw and 'gf' in arms:
        M['gf'] = sv.Graph(sy, pr.Bs, pr.rs, 'face'); o['fnum'] = M['gf'].numbers()
    # worst case over all data: field for unit rows (norm), and against the least field (factor)
    A = np.linalg.qr(sy.D / np.sqrt(sy.d), mode='r'); X = sv.sla.solve_triangular(A, (pr.Bs / np.sqrt(sy.d)).T, trans='T')
    U_, sg, _ = np.linalg.svd(X, full_matrices=False); o['least_row'] = float(sg[len(sg) - 1 - pr.ns]); o['norm'] = 1 / o['least_row']
    R = np.linalg.qr(X, mode='r').T / pr.rs[:, None]
    for a, g in M.items():
        if g.fail is None:
            o['factor_' + a] = float(np.linalg.norm(sy.D @ g.T(R), 2))
    t = time.time()
    try:
        Tr = sv.Tree(sy, pr.Bs, pr.one if False else np.where(np.arange(3 * sy.nl) % 3 == 0, 1 / pr.rs, 1.0)); o['tstat'] = Tr.stat; o['tnum'] = Tr.numbers()
    except Exception as ex:
        o['tree_error'] = repr(ex)[:200]; Tr = None
    D_ = [sy.data(d) for d in datas]; Fs = np.stack([d[0] for d in D_], 1); gs = np.stack([d[1] for d in D_], 1)
    o['mism'] = [float(max(abs(g[::3][lab == k].sum()) for k in range(pr.ns)) / max(abs(g[::3]).sum(), 1e-300)) for g in gs.T]
    ref, o['ref_err'], pm = sv.reference(pr, Fs, gs, G.anchor); o['ref_err'] = o['ref_err'].tolist()
    o['power'] = [float(((sy.D @ ref[:, i]) ** 2).sum()) for i in range(len(datas))]
    o['data'] = {}
    # pressure difference across the gap, between large leaves far from it
    sd = sy.side(); big = sy.area > 0.6 * sy.area.max(); x = sy.cen[:, sy.line[0]]
    ia = int(np.argmax(np.where(big & (sd == 1), x, -9))); ib = int(np.argmin(np.where(big & (sd == -1), x, 99)))
    jump = lambda p: float(p[3 * ia] - p[3 * ib])
    o['cross'] = [jump(pm[:, i]) for i in range(len(datas))]
    for i, dn in enumerate(datas):
        F, g, ur = Fs[:, i], gs[:, i], ref[:, i]; q = o['data'][dn] = {}
        for a in list(arms) + list(extra):
            sign = 1.0 if a == 'turn' else -1.0
            try:
                if a == 'tree':
                    st = lambda g: Tr.once(pr.pj(g * pr.rs)); read = Tr.onceT; back = None
                else:
                    gm = M.get({'turn': 'graph'}.get(a, a))
                    if gm is None:
                        continue
                    if gm.fail:
                        q[a] = dict(fail=gm.fail); continue
                    st = gm.T; back = gm.T; read = lambda f, gm=gm: gm.Tt(f) / pr.rs
                u = np.zeros(sy.n); ps = []
                for k in range(4):
                    u = u + st(g - sy.B @ u); ps.append(pr.rows(u, g))
                    if k == 1:
                        u2 = u.copy()
                r = dict(passes=[[p['mean'], p['scaled']] for p in ps], start=float(np.linalg.norm(sy.D @ u2) / np.linalg.norm(sy.D @ ur)))
                if Tr is not None:
                    U, H = sv.loop(pr, F, g, u2, Tr.cycle, read, back, ur, sign=sign)
                    r['cross'] = jump(H[-1]['p'])
                    f = lambda key, tol: next((k for k, h in enumerate(H) if h[key] < tol), None)
                    r.update(whole8=f('whole', 1e-8), whole10=f('whole', 1e-10), scl8=f('scl', 1e-8), en8=f('en', 1e-8), en6=f('en', 1e-6), steps=len(H) - 1, whole=H[-1]['whole'],
                             en=min(h['en'] for h in H), en_end=H[-1]['en'], rows_mean=max(h['mean'] for h in H), rows_end=H[-1]['mean'], rows_scaled=H[-1]['scaled'], broke=H[-1].get('broke', 0))
                    if f('whole', 1e-8) is not None:
                        h = H[f('whole', 1e-8)]; r.update(at8=[h['en'], h['mean'], h['scaled']])
                q[a] = r
            except Exception as ex:
                q[a] = dict(error=repr(ex)[:200])
    return o


if __name__ == '__main__':
    out, kw = sys.argv[1], sys.argv[2]
    ls = [float(x) for x in sys.argv[3].split(',')]
    forms = sys.argv[4].split(',') if len(sys.argv) > 4 else ['none', 'bw']
    with open(out, 'w') as f:
        for c in kw.split(','):
            k, w = c.split(':')
            for l in ls:
                for fm in forms:
                    t = time.time()
                    try:
                        o = rest(k, w, l, fm, extra=('turn',) if l == 0.1 else ())
                    except Exception as ex:
                        o = dict(kind=k, where=w, l=l, form=fm, error=repr(ex)[:300])
                    o['sec'] = time.time() - t
                    f.write(json.dumps(o) + '\n'); f.flush()
                    print(json.dumps(o)[:3000], flush=True)
