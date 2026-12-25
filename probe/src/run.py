"""run.py out.jsonl [key=val ..] fam:i ..: the promised number of steps against a direct solve on cut rows (each at its own size), refined in twice the digits.
keys: move (size of a move, 0 none), count (moves), seed (scenes), ctl (1: also without selected functions), loads"""
import sys, json, time, numpy as np, scipy.sparse as sp
import rigs, lu, tc
def cg(s, b, xs, kmax=60, tol=1e-8):
    """steps until the true error is under tol; slowest and fastest vector"""
    en = lambda x: float(np.linalg.norm(s.Du @ (s.T0 @ x - xs))); f = s.rest(s.T0T @ b); x = np.zeros_like(f); r = f.copy(); e0 = float(np.linalg.norm(s.Du @ xs)); Z, Rr, al, be = [], [], [], []; d = None; hit = None; best = 1.
    for k in range(1, kmax + 1):
        z = s.M(r); rz = float((r * z).sum())
        if not np.isfinite(rz) or rz <= 0: break
        Z.append(z[:, 0] / np.sqrt(rz)); Rr.append(r[:, 0] / np.sqrt(rz)); d = z if d is None else z + rz / old * d
        if al: be.append(rz / old)
        q = s.rest(s.Kz(d)); al.append(rz / float((d * q).sum())); x = x + al[-1] * d; r = r - al[-1] * q; r = r - np.array(Rr).T @ (np.array(Z) @ r); old = rz; e = en(x) / e0; best = min(best, e)
        if e < tol and hit is None: hit = k
        if hit and k >= max(14, hit + 1) or k > 30 and best < 1e-5: break
    n = len(al); o = dict(steps=hit, best=best, ran=n)
    if n < 2: return o, None, None
    T = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)])
    for i in range(n - 1): T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    w, Q = np.linalg.eigh(T); o.update(lo=float(w[0]), hi=float(w[-1])); f = lambda j: s.T0 @ (np.array(Z[:n]).T @ (Q[:, j] * (-1.)**np.arange(n)))[:, None]; return o, f(0), f(-1)
def en(s, x): return np.linalg.norm(s.Du @ x, axis=0)
def Ku(s, x): return s.Du.T @ (s.Du @ x)
def ref(s, b):
    Y = s.dc; v = type('V', (), dict(F=Y.F, Bm=Y.Bm, D=s.Du, kd=Y.kd, n=Y.n, nl=Y.nl, Inc=Y.Inc)); x, h = lu.solve(v, s.fm, b, np.zeros((Y.F.shape[0], b.shape[1])), np.zeros((Y.Bm.shape[0], b.shape[1])), cut=True, rounds=30); return x, h
def one(s, i, ctl, out):
    P = dict(n=s.n, leaves=s.nl, volmin=float(min(l.vol for l in s.dc.leaves)), least=float(s.least), off=s.offs, moved=s.moved, flo=s.flo, maperr=s.maperr, moment=s.moment, count=s.count, k0=s.k0, N=s.N, dim=s.m, fixed=s.nfix, cpiv=s.cpiv, sel=int(sum(v.shape[1] for v in s.sel)), info=s.info, why=s.why, plant=[sum(bool(i.get('plant')) for i in s.info), sum('plant' in i for i in s.info)], work=dict(tc.FL), work_n=sum(tc.FL.values()) / s.n, mem=s.memory(), step=s.step_work(), t=s.t); rng = np.random.default_rng([rigs.SEED, 79, i]); w = rng.standard_normal(3)
    X = np.zeros((s.n, 1)); Sp = s.dc.sp                                          # a smooth field, group by group at its own box
    for j, g in enumerate(Sp.g):
        c = np.zeros(3); c[g.fr] = g.x0 + g.h / 2 if g.fr else 0
        for d in g.fx: c[d] = g.plane[d]
        X[3 * Sp.off[j]:3 * Sp.off[j + 1]] = np.tile([np.sin(.5 * c[1] + w[0]), c[2] / 5 + .3 * np.cos(.4 * c[0]), np.sin(.3 * c[0] + .2 * c[1] + w[1])], g.n)[:, None]
    b = np.hstack([s.Du.T @ rng.standard_normal((s.Du.shape[0], 1)), Ku(s, X)]); t0 = time.time(); xs, h = ref(s, b); P['ref'] = h[-1]; P['t_ref'] = time.time() - t0; r, vl, vh = cg(s, b[:, :1], xs[:, :1]); P['cg'] = r; add = []
    e0 = en(s, xs); b, xs = b / e0, xs / e0; o = vl is not None and np.isfinite(vl).all()
    if o:
        for v in (vl, vh): v = v / en(s, v); x3 = b[:, :1] + Ku(s, v); add.append(x3)
        x3, h = ref(s, np.hstack(add)); e = en(s, x3); b, xs = np.hstack([b, np.hstack(add) / e]), np.hstack([xs, x3 / e]); P['ref2'] = h[-1]
    t0 = time.time(); c0 = time.process_time(); x, e, rw, why = s.solve(b); P.update(t_solve=time.time() - t0, err=en(s, x - xs).tolist(), bound=e.tolist(), rows=rw.tolist(), refuse=why, rows_ref=(s.fm.rows(s.fm.res((np.zeros((s.F.shape[0], xs.shape[1])), np.zeros((s.dc.Bm.shape[0], xs.shape[1]))), xs))).tolist())
    if ctl:
        C, CT, dg, Lc, m = s.C, s.CT, s.dg, s.Lc, s.nfix; s.C, s.CT, s.dg = C[:, :m].tocsr(), C[:, :m].T.tocsr(), dg[:m]; s.Lc = np.linalg.cholesky(s.Ec[:m, :m]); y, e, _, w2 = s.solve(b[:, -2:] if o else b); P['ctl'] = en(s, y - xs[:, -y.shape[1]:]).tolist(); P['ctl_refuse'] = w2; s.C, s.CT, s.dg, s.Lc = C, CT, dg, Lc
    ok = max(P['err']) < 1e-8; P['verdict'] = ('held' if ok else 'MISS' if not why else 'refused') if max(P['ref'], P.get('ref2', 0)) < 1e-12 else 'no reference'; P['false_alarm'] = bool(ok and why); return P
def ring(i, h, j, n=40):
    """n steps of length h round a closed ring in a random plane"""
    r = np.random.default_rng([rigs.SEED, 6, i]); a, b = np.linalg.qr(r.standard_normal((3, 2)))[0].T; R = h / 2 / np.sin(np.pi / n); t = 2 * np.pi * j / n; return R * ((np.cos(t) - 1) * a + np.sin(t) * b)
def clear(rig, i, h):
    """least distance of the bodies from the outer wall over the ring"""
    lo, hi = [], []
    for j in range(40):
        v = ring(i, h, j)
        for a, b in rig.boxes: lo.append(np.min(a + v - rig.lo)); hi.append(np.min(rig.hi - b - v))
        for p, q, r in getattr(rig, 'caps', []): lo.append(np.min(np.minimum(p, q) - r + v - rig.lo)); hi.append(np.min(rig.hi - np.maximum(p, q) - r - v))
    return min(lo + hi)
def go(out, cid, kw):
    if 'seed' in kw: rigs.SEED = int(kw['seed'])
    fam, i = cid.split(':'); h, m = float(kw.get('move', 0)), int(kw.get('count', 0)); r = np.random.default_rng([rigs.SEED, 5, int(i)]); d = r.standard_normal(3); d /= np.linalg.norm(d); old = None; np.seterr(all='ignore')
    for j in range(int(kw.get('first', 0)), m + 1):
        rig, pl, H, words = rigs.scene(fam, i); v = j * h * d if 'ring' not in kw else ring(int(i), h, j); rig = rigs.move(rig, v) if j else rig
        if old is not None: [p.free() for _, p in old.P]
        tc.PLANT[0] = int(kw.get('ctl', 0)) and j == 0; 
        try: s = tc.Tiles(rig, pl, old=old)
        except tc.Refusal as E: print('REFUSED: ' + str(E), flush=True); open(out, 'a').write(json.dumps(dict(case=cid, pose=j, stopped=str(E), words=words)) + '\n'); old = None; continue
        P = one(s, int(i) * 1000 + j, int(kw.get('ctl', 0)) and j == 0, out); P.update(case=cid, words=words, pose=j, H=H, move=h, seed=rigs.SEED); open(out, 'a').write(json.dumps(P, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')
        W = P['work_n'] / 3300; s_n = s.n; print(cid, words, j, P['verdict'], 'err', ['%.1e' % v for v in P['err']], 'bound', ['%.1e' % v for v in P['bound']], 'N', P['N'], 'cg', P['cg'], 'ref', P['ref'], P.get('ref2'), 'refuse', P['refuse'], 'ctl', P.get('ctl'), 'count', P['count'], 'sel', P['sel'], 'dim', P['dim'], 'cycles %.0f' % W, {k: round(v / s.n / 3300, 1) for k, v in P['work'].items()}, 'step %.2f' % (sum(P['step'].values()) / s_n / 3300), 'mem', {k: round(v) for k, v in P['mem'].items()}, 'least', P['least'], 'cpiv', P['cpiv'], 'flo', P['flo'], 'tries', sum(i['tries'] for i in P['info']), 'rounds', sum(i['rounds'] for i in P['info']), 'off', s.offs, 'moved', s.moved, P['t'], round(P['t_ref']), round(P['t_solve']), flush=True); old = s
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
    for c in [a for a in sys.argv[2:] if '=' not in a]:
        try: go(sys.argv[1], c, kw)
        except tc.Refusal as E: print('REFUSED: ' + str(E), flush=True); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, stopped=str(E), words=rigs.scene(*c.split(':'))[3])) + '\n')
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
