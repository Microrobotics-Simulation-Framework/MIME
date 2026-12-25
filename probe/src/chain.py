"""chain.py out.jsonl fam:i step count: the body moves by `step` cells, `count` times. Selected functions are taken over from the last pose, one Cholesky factor
a tile says yes or no, only what is missing is computed; tiles solved exactly through one SPARSE factor each. Then the promised steps against a direct solve."""
import sys, json, time, numpy as np, scipy.linalg as sl, scipy.sparse as sp
from pypardiso import PyPardisoSolver
import cnt, rigs, score, move
TAU = 1.5

class Patch:
    """the tile with its strips: energy projection on the fields in the rows supported there, through one sparse symmetric indefinite factor"""
    def __init__(p, s, t, eps=1e-11):
        T = s.T[t]; o = [k[0] if k[1] == t else k[1] for k in T['fs']]; p.U = U = np.sort(np.concatenate([T['F']] + [s.fc[k] for k in T['fs']] + [s.S[k, j]['F'] for k, j in zip(T['fs'], o)]).astype(int)); cells = np.array(T['cells'])
        R = s.R[s.rr(cells)][:, U].tocsr(); G = s.Gn[s.rw(cells)][:, U].tocsr(); p.n, p.m = len(U), G.shape[0]; M = sp.triu(sp.bmat([[(R.T @ R) + 1e-15 * sp.identity(p.n), G.T], [G, -eps * sp.identity(p.m)]]), format='csr'); M.sort_indices(); p.M = M; p.ps = PyPardisoSolver(mtype=-2)
        for i, v in {1: 1, 2: 2, 8: 0, 10: 13, 11: 1, 13: 1, 18: -1, 19: -1, 21: 1}.items(): p.ps.set_iparm(i, v)
        p.ps.factorize(M); p.nnz = int(p.ps.get_iparm(18)); p.mflop = int(p.ps.get_iparm(19)); p.neg = int(p.ps.get_iparm(23)); p.pert = int(p.ps.get_iparm(14))
    def __call__(p, r): return p.ps.solve(p.M, np.asfortranarray(np.vstack([r[p.U], np.zeros((p.m, r.shape[1]))])))[:p.n]

def check(A1, A2, S):
    """one Cholesky: tau - (piece energy, span S out) in the tile energy's own coordinates. True: the number left is under tau"""
    L = np.linalg.cholesky(A1.T @ A1).T if np.linalg.cond(A1) < 1e7 else np.linalg.qr(A1, mode='r'); C = sl.solve_triangular(L, A2.T, trans='T').T
    if S.shape[1]: q = np.linalg.qr(L @ S)[0]; C = C - (C @ q) @ q.T
    try: np.linalg.cholesky(TAU * (1 + 1e-9) * np.eye(len(L)) - C.T @ C); return True
    except np.linalg.LinAlgError: return False

def mend(A1, A2, S):
    U, d, Vt = np.linalg.svd(A1); k = d > 1e-11 * d[0]; B = Vt[k].T / d[k]
    if S.shape[1]: J = np.diag(d[k]) @ Vt[k] @ S; q = sl.qr(J)[0][:, np.linalg.matrix_rank(J):]
    else: q = np.eye(int(k.sum()))
    C = A2 @ (B @ q); w, Q = np.linalg.eigh(C.T @ C); X = B @ (q @ Q[:, w > TAU]); return X / np.maximum(np.linalg.norm(X, axis=0), 1e-300), float(w[-1])

def prune(A1, A2, S, keep=1.):
    """functions of the span that no longer need to be there (quotient under `keep`); the Cholesky check comes after, so nothing rests on this choice"""
    if not S.shape[1]: return S
    q, r = np.linalg.qr(A1 @ S); d = abs(np.diag(r)); ok = d > 1e-10 * d.max(); S, r = S[:, ok], np.linalg.qr(A1 @ S[:, ok])[1]; C = sl.solve_triangular(r, (A2 @ S).T, trans='T').T; w, Q = np.linalg.eigh(C.T @ C); X = S @ sl.solve_triangular(r, Q[:, w > keep]); return X / np.maximum(np.linalg.norm(X, axis=0), 1e-300)

PRUNE = [False]
def go(out, cid, h, m):
    t0 = time.time(); fam, i = cid.split(':'); r = np.random.default_rng([rigs.SEED, 5, int(i)]); d = r.standard_normal(3); d /= np.linalg.norm(d); o = dict(case=cid, words=rigs.scene(fam, i)[3], step=h, poses=[]); old = None; sel = None
    for j in range(int(m) + 1):
        rig, pl, H, _ = rigs.scene(fam, i); s = score.setup(rigs.move(rig, j * h * d) if j else rig, pl, H); P = dict(j=j, n=s.n, leaves=s.nl, own=sum(S.shape[1] for S in s.sel), volmin=float(min(l.vol for l in s.dc.leaves)), graph_fail=s.graph_fail); new = []
        if j:
            ok, add, w = [], [], []; tid = {k: a for a, k in enumerate(old.txy)}
            for t, k in enumerate(s.txy):
                a = tid[k]; old.sel = sel; S = move.carry(old, s, a, sel[a]); S = S[:, np.linalg.norm(S, axis=0) > 1e-12]; S = np.linalg.qr(S / np.linalg.norm(S, axis=0))[0] if S.shape[1] else S; A1, A2 = move.pencil(s, t); S = prune(A1, A2, S) if PRUNE[0] else S; y = check(A1, A2, S); X, top = mend(A1, A2, S); ok.append(y); w.append(top)
                if X.shape[1]: S = np.hstack([S, X])
                add.append(X.shape[1]); new.append(S)
                if X.shape[1] and not check(A1, A2, S): P['still'] = P.get('still', 0) + 1
            P.update(yes=int(sum(ok)), added=add, agree=int(sum((a == 0) == b for a, b in zip(add, ok))), number=float(max(w))); s.sel = new
        sel = s.sel; old = s; P['used'] = sum(S.shape[1] for S in sel); Q, c = s.coarse(); P['coarse'] = c; pt = [Patch(s, t) for t in range(s.nt)]; P.update(nnz=[p.nnz for p in pt], mflop=[p.mflop for p in pt], na=[T['na'] for T in s.T], nin=[len(T['F']) for T in s.T], neg_wrong=int(sum(p.neg != p.m for p in pt)), pert=int(sum(p.pert for p in pt)))
        l = s.sv.lv; st = [(len(C), Y.shape[1], sum(len(A[1]) for A in q), sum(len(x) for x in [l[k].D[a] for a, _, _ in q])) for k in range(len(l)) for C, Y, q in s.sv.patch[k]]; P['stars'] = dict(count=len(st), chol=float(sum((a + 4 * len_ / 81)**3 / 3 for a, _, _, len_ in st)), dense=float(sum(2 * len_ * a * a + 9 * a**3 for a, _, _, len_ in st)), store=float(sum(a * b for a, b, _, _ in st))); P['cycle_work'] = cnt.Cyc(s, range(s.nl)).work
        def E(r):
            x = np.zeros_like(r)
            for p in pt: x[p.U] += p(r)
            return x
        y = np.random.default_rng(1).standard_normal((s.n, 1)); b = s.RT @ (s.R @ y); e0, e1 = s.exact(b), E(b); P['same_as_dense'] = float(score.en(s, e0 - e1)[0] / score.en(s, e0)[0])
        M = lambda r: (lambda z: (lambda y: z + y - Q(s.K(y)))(E(r - s.K(z))))(Q(r)); k0 = int(s.onleaf.max()); N = cnt.steps(1 / TAU, k0); rng = np.random.default_rng([rigs.SEED, 78, int(i), j]); D = score.Direct(s.R, s.Gn)
        strip = lambda b: b - s.G.T @ s.dc.pj(s.gr.read((b.T / s.sc).T)) if s.gr else b
        b = s.RT @ rng.standard_normal((s.R.shape[0], 1)); xs = D(b); e = score.en(s, xs); b, xs = strip(b) / e, xs / e; r1, vl, vh = score.cg(s, M, b, xs); P['cg'] = r1
        for v in (vl, vh):
            if v is not None and np.isfinite(v).all(): v = D(s.RT @ (s.R @ v)); x3 = xs[:, :1] + v / score.en(s, v); e = score.en(s, x3); xs = np.hstack([xs, x3 / e]); b = np.hstack([b, strip(s.RT @ (s.R @ x3)) / e])
        x, _ = score.cheb(s, M, 1 / TAU, k0, N, b); P['N'] = N; P['err'] = score.en(s, x - xs).tolist(); P['t'] = round(time.time() - t0); o['poses'].append(P)
        for p in pt: p.ps.free_memory(everything=True)
        print(cid, j, {k: P.get(k) for k in ('own', 'used', 'yes', 'agree', 'number', 'still', 'N', 'err', 'same_as_dense', 'cg', 'neg_wrong', 'pert', 'volmin', 't')}, 'added', sum(P.get('added', [0])), 'nnz/n', sum(P['nnz']) / s.n, 'Mflop', sum(P['mflop']), 'stars', P['stars'], 'cycle', P['cycle_work'], flush=True)
    open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')

if __name__ == '__main__':
    for c in sys.argv[2:-2]:
        try: go(sys.argv[1], c, float(sys.argv[-2]), int(sys.argv[-1]))
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
