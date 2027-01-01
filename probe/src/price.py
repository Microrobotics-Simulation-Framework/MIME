"""price.py OUT.json NAME:POINT[:t] [key=value ...]: unknowns, points, pieces, condition after diagonal scaling, conjugate-gradient steps (plain diagonal; own blocks) of the step's symmetric solve"""
import sys, json, time, numpy as np, form as fo, scene10 as sc, cg, run as rn, step as st, scipy.sparse as sp, scipy.sparse.linalg as sl, lay as ly
out = []
def main(a):
    o = dict(z.split('=') for z in a[2:]); kw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; lev = float(o.get('level', 1)); dt = float(o.get('dt', .05))
    for b in a[1].split(','):
        n, p, *t = b.split(':'); t = float(t[0]) if t else .5; d = sc.load(n); rho = dict(d['rho'], REST=0.)[p]; k = dict(kw)
        if 'law' in k or 'wall' in k: k.setdefault('lay', dt)
        k.setdefault('n', ly.LAW['n'] if k.get('law') else 64 if p == 'HARD' else 32); F = fo.Form(d['room'], d['bodies'], rho, level=lev, **k); free = d['move']['kind'] == 'free'; q, v = (d['q0'], np.ones((len(d['q0']), 3))) if free else (sc.pose(d)(t), sc.rate(d)(t)); c = F.place(q); w = time.time(); pc = F.pieces(c); w1 = time.time(); M, K, _ = F.sums(c, pc, 3); w2 = time.time(); Mw, Kw = F.weakm(c); A = (K+F.eps*Kw+(M+F.eps*Mw)/dt).tocsr(); fr = np.setdiff1d(np.arange(F.n), F.told); B = A[fr][:, fr]; s = sp.diags(1/np.sqrt(B.diagonal())); S = sp.csr_matrix(s@B@s); f = st.factor(S, True); op = sl.LinearOperator(S.shape, matvec=lambda x: np.ravel(f(x))); hi = sl.eigsh(S, 1, which='LA', tol=1e-3, return_eigenvectors=False)[0]; lo = 1/sl.eigsh(op, 1, which='LA', tol=1e-3, return_eigenvectors=False)[0]; r = cg.compare(F, A, np.zeros(F.n), F.told, np.ravel(v).astype(float))
        z = dict(scene=n, point=p, keys=' '.join(a[2:]), unknowns=F.n, points=len(pc[1]), pieces=len(pc[3]), filled=int(B.nnz), cond=float(hi/lo), cut_s=w1-w, sum_s=w2-w1, **{k: [v['steps'], v['off']] for k, v in r.items()}); out.append(z); print(z, flush=True); json.dump(out, open(a[0], 'w'))
if __name__ == '__main__':
    J = [[]]
    for z in sys.argv[1:]: J.append([]) if z == '--' else J[-1].append(z)
    main([J[0][0]]+J[0][1:]); [main([J[0][0]]+j) for j in J[1:]]
