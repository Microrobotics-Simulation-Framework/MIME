"""r1.py MINUTES CASE ...: the first code, unchanged, on the listed cases in one process; one record a case, out/CASE.json."""
import gc, json, os, resource, sys, time
import numpy as np, scipy.linalg as sla
import poses, mg, sysb, mot, direct
mg.KCUT = 1e-10; mg.PARTS = True; mg.KEEP = False
nr = np.linalg.norm
C = json.load(open('cases.json')); os.makedirs('out', exist_ok=True)


class Rows:
    def __init__(s, D, pm, tr=False): s.D, s.pm, s.tr = D, pm, tr
    def __matmul__(s, x):
        if not s.tr: return s.D @ x[s.pm]
        z = s.D.T @ x; u = np.empty_like(z); u[s.pm] = z; return u


def one(name, limit=60):
    t0 = time.time(); c = C[name]; ecc = c.get('ecc', c['b'] - c['a'] - c['gap'])
    OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR)
    mg.HITS.clear(); Y = sysb.Sys(0, 3, 3., 1., ecc, mgon=False); S, Lf = Y.S, Y.Lf; F, G, D0, net = mot.six(S, Lf)
    lev = np.array([k for k, x in S.leaf]); sz = S.piv[:, 0] / (S.h0 / 2.**lev)**3
    rec = dict(fmt=1, code='first', case=name, group=c['group'], arm='base', shape=dict(kind='spheres', a=c['a'], b=c['b'], off=c['off'], d=c['d'], ecc=ecc, gap=c['gap']), rig=dict(h=1., L=3, m=3., finest=.125, film_cells=c['gap'] / .125),
               size=dict(unknowns=int(Lf.n), rows=int(Lf.B.shape[0]), pieces=len(sz)), birth=dict(least_share=float(sz.min()), level=int(lev[int(sz.argmin())]), under=[int((sz < x).sum()) for x in (1e-3, 1e-6, 1e-9, 1e-12, 1e-15)]))
    LU, info = direct.lu(S, Lf, F, G); rec['direct'] = dict(residual=info['res'], rounds=info['its']); gc.collect()
    M = mg.MG(S, Lf, tol=1e-10, patch='star', null='drop'); st = {}; row = []; kept = []
    for k, v in M.info.items():
        if len(v):
            st[k] = [float(v[:, 0].min()), float(v[:, 5].min()), float(v[:, 1].max())]; kept.append((float(v[:, 5].min()), k))
            if k[0] == 'T': q = v[v[:, 2] > 0]; row += q[:, 0].tolist()
    row = np.array(row); rec['least_row_any'] = float(row.min()); rec['merges'] = dict(number=len(row), under=[int((row < 10.**-e).sum()) for e in (2, 3, 4, 5, 6, 8)], by_table=st); k = min(kept); rec['energy_cut'] = dict(least_kept=k[0], distance=k[0] / 1e-10, where=k[1])
    for l in M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
    D_ = M.lev[0].D; Lf.D = Lf.Dt = None; Dk, Dkt = Rows(D_, M.perm), Rows(D_, M.perm, True); B, Bt = Lf.B, Lf.Bt; one_ = S.one
    pj = lambda p: p - np.outer(one_, one_ @ p); K = lambda x: Dkt @ (Dk @ x); gn = nr(G, axis=0)
    tree = lambda g: M.tree(g, y=False)[0]
    def start(g): u = tree(g); return u + tree(g - pj(B @ u))
    def true(U, P, r=100.): f = F + r * (Bt @ G); q = f - K(U) - r * (Bt @ (B @ U)) - Bt @ pj(P); g = G - pj(B @ U); return float((np.sqrt((q**2).sum(0) + (g**2).sum(0)) / np.sqrt((f**2).sum(0) + (G**2).sum(0))).max())
    vol = lambda U: float((nr(pj(B @ U) - G, axis=0) / gn).max())
    def Er(U): y = Dk @ U; x = F.T @ U; return D0 - x - x.T + y.T @ y
    Us, Ps = LU; uK = nr(Dk @ Us, axis=0); Ed = Er(Us); Ed = (Ed + Ed.T) / 2; nD = nr(Ed); rec['drag_direct'] = Ed.tolist()
    dist = lambda U: float((nr(Dk @ (U - Us), axis=0) / uK).max())
    U = start(G); rec['start'] = dict(distance=dist(U), rows=vol(U)); rr = F - K(U); p = pj(M.treeT(rr)); rr = rr - Bt @ p; rec['one_cycle'] = float((nr(pj(B @ mg.cyclec(M, rr)), axis=0) / gn).max())
    H = []; Q = None; hit = None; why = 'limit'; Uh = None
    for k in range(limit + 1):
        rr = F - K(U); p = pj(M.treeT(rr)); rr = rr - Bt @ p; w = true(U, p)
        if not np.isfinite(w): why = 'broke'; break
        E = Er(U); H.append([w, None, vol(U), float(nr(E - Ed) / nD)])
        if w < 1e-8 and hit is None: hit = k; why = 'stopped'; Uh = U
        if w < 1e-10 or k == limit or (hit is not None and k >= hit + 4): break
        Z = mg.cyclec(M, rr)
        if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
        try: s = nr(Dk @ Z, axis=0); Z = Z / s; q, r = np.linalg.qr(Dk @ Z); Q = sla.solve_triangular(r, Z.T, trans='T').T
        except Exception: why = 'broke' if hit is None else why; break
        U = U + Q @ (Q.T @ rr)
    e = H[hit] if hit is not None else H[-1]; Uh = U if Uh is None else Uh; rec['drag_loop'] = Er(Uh).tolist()
    rec['loads'] = dict(six=dict(steps=hit, reason=why, rows_start=H[0][2], rows1=H[min(1, len(H) - 1)][2], rows_stop=e[2], rows_worst=max(h[2] for h in H), floor=min(h[0] for h in H), floor_step=int(np.argmin([h[0] for h in H])), run=len(H) - 1, drag_error=e[3], energy_error=dist(Uh), history=H))
    rec['seconds'] = time.time() - t0; rec['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; json.dump(rec, open('out/%s.json' % name, 'w'), indent=0)
    x = rec['loads']['six']; print(name, 'steps', hit, why, 'floor %.1e rows %.1e drag %.1e least %.1e kept %.1e dist %.1e one %.1e  %.0f s' % (x['floor'], x['rows_stop'], x['drag_error'], rec['least_row_any'], k_(rec), rec['start']['distance'], rec['one_cycle'], rec['seconds']), flush=True)


def k_(r): return r['energy_cut']['least_kept']


T0 = time.time(); left = []
for n in sys.argv[2:]:
    if time.time() - T0 > 60 * float(sys.argv[1]): left.append(n); continue
    try: one(n)
    except Exception as e: print('FAILED', n, type(e).__name__, str(e)[:200], flush=True); open('out/failed.txt', 'a').write(n + '\n')
    gc.collect()
if left: open('out/left.txt', 'w').write('\n'.join(left) + '\n'); print('left', len(left))
