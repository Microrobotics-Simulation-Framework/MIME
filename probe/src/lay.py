"""lay.py OUT ARMS=CASE ...: the loop with the graph start, the multiplier read by the graph and every correction put back into the rows' kernel by the graph's map (z - T B z); six motions of the body; beside a direct solve where it fits.
Arms: plain, big, chain, chainB (chains on every level + cut leaves counted with the cell across their largest wet face), tubeS. Numbers only."""
import sys, json, time, gc, resource, traceback, numpy as np, scipy.linalg as sla, scipy.sparse as sp
import mg, rooms, runs, gs, mot, direct
nr = np.linalg.norm
def solve(S, Lf, M, GR, F, G, D0, steps, tol):
    D = Lf.D.tocsr()[:Lf.nk]; Dt = D.T.tocsr(); B, Bt = Lf.B, Lf.Bt; one = S.one; pj = lambda p: p - np.outer(one, one @ p); K = lambda x: Dt @ (D @ x); r_ = 100.
    f = F + r_ * (Bt @ G); den = np.sqrt((f**2).sum(0) + (G**2).sum(0)); U = GR.start(G); Q = None; H = []; E = []
    for k in range(steps + 1):
        rr = F - K(U); p = pj(GR.read(rr)); rr = rr - Bt @ p; BU = pj(B @ U); g = G - BU; q = rr + r_ * (Bt @ (G - B @ U)); V = D @ U; e = D0 - F.T @ U - U.T @ F + V.T @ V
        H.append([float((np.sqrt((q**2).sum(0) + (g**2).sum(0)) / den).max()), float((nr(g, axis=0) / np.where(nr(G, axis=0) > 0, nr(G, axis=0), 1)).max())]); E.append((e + e.T) / 2)
        if H[-1][0] < tol or k == steps or not np.isfinite(H[-1][0]): break
        Z = mg.cyclec(M, rr); Z = Z - GR.T(pj(B @ Z))
        if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
        s = nr(D @ Z, axis=0); Z = Z / s; R = np.linalg.qr(D @ Z)[1]; Q = sla.solve_triangular(R, Z.T, trans='T').T; U = U + Q @ (Q.T @ rr)
    return H, E, U
def work(M):
    """numbers touched a step by the cycle, and stored: stars, chains (kept as their small functions and two numbers each), transfers, roots"""
    o = dict(star=0, chain=0, P=0, D=0, work_star=0, work_chain=0, work_rest=0, cover=[]); ch = {c['level']: c for c in getattr(M, 'chinfo', None) or []}
    for i, l in enumerate(M.lev):
        c = 1 if i == len(M.lev) - 1 else 2; nz = np.diff(l.D.indptr); isc = [len(l.starcells[q]) == 0 for q in range(len(l.pl))] if hasattr(l, 'starcells') else [False] * len(l.pl)
        a = sum(int(l.Y[q].size) for q in range(len(l.pl)) if not isc[q]); o['star'] += a; o['work_star'] += 2 * c * (a + sum(int(nz[l.pl[q]].sum()) for q in range(len(l.pl)) if not isc[q]))
        if int(l.M.K) in ch: b = ch[int(l.M.K)]['numbers'] + 2 * ch[int(l.M.K)]['functions']; o['chain'] += b; o['work_chain'] += 2 * c * (b + sum(int(nz[l.pl[q]].sum()) for q in range(len(l.pl)) if isc[q]))
        o['D'] += int(l.D.nnz)
        if c == 2: o['P'] += int(l.P.nnz); o['work_rest'] += 2 * int(l.D.nnz) + 2 * int(l.P.nnz)
        cnt = np.bincount(np.concatenate(l.pl), minlength=l.n); o['cover'].append([int(l.M.K), int(cnt.max()), round(float(cnt.mean()), 2)])
    return o
def one(c, out, path, steps=70, tol=1e-10):
    A, case = c.split('='); t0 = time.time(); S = rooms.make(case); Lf = rooms.system(S); F, G, D0, net = mot.six(S, Lf); h = S.h0 / 2.**np.array([k for k, _ in S.leaf]); rel = S.piv[:, 0] / h**3
    ref = None; info = {}
    if Lf.n < 30000:
        try:
            (U, p), info = direct.lu(S, Lf, F, G); D = Lf.D.tocsr()[:Lf.nk]; V = D @ U; e = D0 - F.T @ U - U.T @ F + V.T @ V; ref = (e + e.T) / 2; info['rows'] = float((nr(S.one[:, None] * 0 + (Lf.B @ U - G) - np.outer(S.one, S.one @ (Lf.B @ U - G)), axis=0) / nr(G, axis=0)).max())
        except Exception as ex: info = dict(fail=str(ex)[:200])
    edge = mg.wet(S); GR = None
    for arm in A.split(','):
        r = dict(case=case, arm=arm, unknowns=int(Lf.n), by=S.nleaf, cut=int((rel < 1 - 1e-12).sum()), piece=float(rel.min()), direct=info, net=float(abs(net).max())); t1 = time.time(); M = None
        try:
            X, inf = runs.sets(S, arm if arm != 'big' else 'plain'); M = mg.MG(S, Lf, null='drop', extra=X, chains=arm if arm[:5] == 'chain' else None, home=mg.homes(S) if arm[-1] == 'B' or arm == 'big' else None)
            if GR is None: GR = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, edge)
            r['store'] = work(M); r['chains'] = getattr(M, 'chinfo', None)
            H, E, U = solve(S, Lf, M, GR, F, G, D0, steps, tol); a = np.array(H); f = lambda t: next((int(i) for i in np.flatnonzero(a[:, 0] < t)), None); k = f(1e-8); r.update(count=k, count10=f(1e-10), floor=float(a[:, 0].min()), rows=float(a[-1, 1]), start_rows=float(a[0, 1]), hist=[float(x) for x in a[:, 0]], D=E[-1].tolist())
            if k is not None: r['D8'] = E[k].tolist()
            if ref is not None: r['err'] = [float(nr(E[j] - ref) / nr(ref)) for j in ([k] if k is not None else []) + [len(E) - 1]]; r['ref'] = ref.tolist()
        except Exception: r['fail'] = traceback.format_exc()[-600:]
        r.update(sec=time.time() - t1, gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20); out.append(r); json.dump(out, open(path, 'w')); del M; gc.collect(); s = r.get('store', {})
        print('%-30s %-7s' % (case, arm), 'n', r['unknowns'], 'cut', r['cut'], 'steps', r.get('count'), r.get('count10'), 'floor %.1e' % r.get('floor', np.nan), 'rows %.0e' % r.get('rows', np.nan), 'err', ['%.0e' % x for x in r.get('err', [])], 'direct', info.get('res', info.get('fail')), 'chain/star %.3f' % (s.get('chain', 0) / max(s.get('star', 1), 1)), 'work %.2e' % sum(s.get(q, 0) for q in ('work_star', 'work_chain', 'work_rest')), 'cover', s.get('cover', [])[:2], r.get('fail', ''), '%.0f s %.1f GiB' % (r['sec'], r['gib']), flush=True)
if __name__ == '__main__':
    out = []
    for c in sys.argv[2:]:
        try: one(c, out, sys.argv[1])
        except Exception: traceback.print_exc(); print('FAILED', c, flush=True)
