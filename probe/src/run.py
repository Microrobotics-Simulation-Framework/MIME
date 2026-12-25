"""run.py NAME key=value ...: one case, both reads (direct, loop). Numbers to out/NAME.json"""
import sys, json, os, time, resource, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import cases, form, mg, gs
nr = np.linalg.norm
def direct(Fm, GR, shift=1e-7):
    from pypardiso import PyPardisoSolver
    sc = 1 / np.sqrt(Fm.kdiag); K = (Fm.Dk.T @ Fm.Dk).tocsr(); K = (sp.diags(sc) @ K @ sp.diags(sc)).tocsr(); B = (Fm.B @ sp.diags(sc)).tocsr(); n, m = Fm.n, B.shape[0]; A = sp.bmat([[K, B.T], [B, -shift * sp.identity(m)]]).tocsr(); A.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(A); G = GR.pj(Fm.G); q = np.vstack([sc[:, None] * Fm.F, G]); y = 0 * q; h = []; best = None
    for _ in range(40):
        p = GR.pj(y[n:]); e = np.vstack([q[:n] - sc[:, None] * (Fm.Dk.T @ (Fm.Dk @ (sc[:, None] * y[:n]))) - B.T @ p, q[n:] - GR.pj(B @ y[:n])]); h.append(float((nr(e, axis=0) / nr(q, axis=0)).max()))
        if best is None or h[-1] < best[0]: best = (h[-1], y.copy())
        if h[-1] < 1e-14 or len(h) > 8 and h[-1] > .5 * h[-6]: break
        y = y + ps.solve(A, np.asfortranarray(e))
    ps.free_memory(everything=True); y = best[1]; return sc[:, None] * y[:n], GR.pj(y[n:]), best[0], len(h)
def go(q, log=print):
    t0 = time.time(); fl, cu, mo, cen = cases.make(q); S = form.Lattice(cu); lift = q.get('lift') or ('room' if q['split'] else 'plain'); Fm = form.Form(S, mo, lift, int(q.get('ng', 4)), int(q.get('nq', 8)), cen); n = Fm.n; nl = Fm.M.nc
    res = dict(q=q, lift=lift, leaves=nl, n=n, flat=cu.n, levels=np.bincount(cu.k).tolist(), two_bits=int((cu.bits > 1).sum()), both_rooms=int(cu.both), phi=cu.phi, off=[float(x) for x in cu.off], area_err=float(cu.area.sum() / fl.area - 1), face_lost=cu.lost, net=Fm.net, least_piece=float((cu.area * 4.**cu.k / cu.h0**2).min()), sets=int(S.set.max() + 1)); log(res, '%.0f s' % (time.time() - t0))
    mg.KEEP = False; mg.PARTS = True; t1 = time.time(); M = mg.MG(S, Fm, nmin=10**9, null='drop'); D0_ = M.lev[0].D; GR = gs.Graph(Fm, S, D0_, M.perm, M.rowd, Fm.edge); res.update(short=[[int(l.M.K), len(l.badT)] for l in M.lev if l.badT], gsets=int(GR.nset), fail=GR.fail, bad=bool(GR.F.bad), cond=GR.F.cond, mg_levels=[(int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)) for l in M.lev], bytes=8 * int(sum(l.pack[3].size for l in M.lev) + sum(l.D.nnz * 1.5 for l in M.lev) + sum(1.5 * (l.P.nnz + l.Tt.nnz) for l in M.lev[:-1]))); log(res['mg_levels'], res['short'], 'graph', res['gsets'], res['cond'], '%.0f s' % (time.time() - t1))
    K = lambda x: Fm.Dk.T @ (Fm.Dk @ x); B, Bt, F = Fm.B, Fm.Bt, Fm.F; G = GR.pj(Fm.G); res['datum_out'] = float(nr(G - Fm.G) / nr(Fm.G)); nG = nr(G, axis=0); nG = np.where(nG < 1e-10 * nG.max(), nG.max(), nG)
    E = lambda U: (lambda V: Fm.D0 - F.T @ U - U.T @ F + V.T @ V)(Fm.Dk @ U)
    def true(U, P): f = F + 100 * (Bt @ G); r = f - K(U) - 100 * (Bt @ GR.pj(B @ U)) - Bt @ P; g = G - GR.pj(B @ U); return float((np.sqrt((r**2).sum(0) + (g**2).sum(0)) / np.sqrt((f**2).sum(0) + (G**2).sum(0))).max())
    try: Us, Ps, h, it = direct(Fm, GR); Ds = E(Us); res['direct'] = dict(res=h, its=it, D=Ds.tolist(), true=true(Us, Ps), rows=float((nr(GR.pj(B @ Us) - G, axis=0) / nG).max()), react=(Fm.D0 - F.T @ Us - G.T @ Ps).tolist())
    except ImportError: Us = None
    left = lambda U: float((nr(GR.pj(B @ U) - G, axis=0) / nG).max())
    def loop(U, meet, back, steps=int(q.get('steps', 45)), read=GR.read):
        Q = None; h = []
        for k in range(steps + 1):
            rr = F - K(U); p = GR.pj(read(rr)); rr = rr - Bt @ p; h.append((true(U, p), left(U)))
            if h[-1][0] < 1e-10 or k == steps or not np.isfinite(h[-1][0]): break
            Z = mg.cyclec(M, rr)
            if back: Z = Z - GR.T(GR.pj(B @ Z))
            if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
            s = nr(Fm.Dk @ Z, axis=0); Z = Z / s; _, r = np.linalg.qr(Fm.Dk @ Z); Q = sla.solve_triangular(r, Z.T, trans='T').T; U = U + Q @ (Q.T @ rr)
            if meet: U = GR.meet(U, G)
        return U, p, h
    for nm in q.get('arms', 'zg').split('+'):
        try: U, P, h = loop(GR.start(G), nm == 'gsr', nm == 'zg'); H = np.array(h); f = lambda t: next((int(i) for i in np.flatnonzero(H[:, 0] < t)), None); res[nm] = dict(steps8=f(1e-8), steps10=f(1e-10), hist=h, D=E(U).tolist()); log(nm, f(1e-8), f(1e-10), 'last', h[-1])
        except Exception as e: res[nm] = dict(fail=repr(e)[:200]); log(res[nm])
    if Us is None: Us, Ps = U, P
    D = E(Us); D = (D + D.T) / 2; res['D'] = D.tolist(); res['per'] = S.h0; res['asym'] = float(abs(E(Us) - E(Us).T).max() / abs(D).max())
    # pressure at asked points: rows act on q = (1, (x - a) / l - mt), multiplier of leaf i in raw rows is Mm' P
    if q.get('probe'):
        lam = np.einsum('cji,cjn->cin', Fm.Mm, Ps.reshape(-1, 4, Ps.shape[1])); o = []
        for x in q['probe']:
            X = np.array([*cu.f(*x), .5 * S.h0 / 2**S.L]); best = [i for i in range(nl) if (X[2] >= Fm.M.cells[i].x0[2]) and (X[2] < Fm.M.cells[i].x0[2] + Fm.M.cells[i].h) and any(inside(p, X[:2]) for p in cu.P[S.flat[Fm.leaf_of[i]]])]
            i = best[0]; c = Fm.M.cells[i]; o.append((np.array([1., *((X - c.a) / c.l - Fm.mt[i])]) @ lam[i]).tolist())
        res['p'] = o
    res['wall_s'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; return res
def inside(p, x): u = np.roll(p, -1, 0) - p; r = x - p; return (u[:, 0] * r[:, 1] - u[:, 1] * r[:, 0] >= 0).all()
def val(v):
    try: return json.loads(v)
    except ValueError: return v
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); np.set_printoptions(linewidth=180, precision=6); common = dict(t.split('=') for t in sys.argv[2:] if ':' not in t.split('=')[0]); runs = [common]
    for k, v in list(common.items()):
        if ';' in v: runs = [{**r, k: x} for r in runs for x in v.split(';')]
    out = []
    for r in runs:
        q = {k: val(v) for k, v in r.items()}
        try: o = go(q, lambda *a: None); print({k: q[k] for k in list(common) if k not in ('kind', 'h0')}, 'both', o['both_rooms'], 'two', o['two_bits'], 'leaves', o['leaves'], 'n', o['n'], 'steps', [(k, o[k].get('steps8'), o[k].get('steps10')) for k in q.get('arms', 'zg').split('+')], 'short', o['short'], '%.0f s %.1f GiB' % (o['wall_s'], o['rss_gib']), '\n', np.array(o['D']) / o['per'], o.get('p'), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); o = dict(q=q, error=repr(e)[:300])
        out.append(o); json.dump(out, open('out/%s.json' % sys.argv[1], 'w'))
