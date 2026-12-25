"""d2.py out.jsonl NS spec ...: at iterates 4, 12, 24: E over truth as built (squared moment solve), with the moment problem solved by an orthogonal factorisation (not squared), and where eta sits"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, score
from score import *
DOQR = sys.argv[1].endswith('q.jsonl')
def mk(n):
    class BN(Bound): pass
    BN.NS = n; return BN
def ranks(B, T, x, t, pc):
    """eta^2 and the true energy, leaf by leaf, along each leaf's own energy directions counted from the softest; sums over full and cut leaves"""
    S = B.S; e = np.asarray(x[:, :1] - T.x[:, :1], float); cs = np.cumsum([0] + B.dims); q = B.Q @ t[:, :1]; o = dict(full_eta=np.zeros(8), full_true=np.zeros(8), cut_eta=np.zeros(8), cut_true=np.zeros(8)); L = []
    for c in range(S.N):
        U, sg, V = np.linalg.svd(S.R[c] @ B.Z[c], full_matrices=False); a = (q[cs[c]:cs[c + 1], 0] ** 2)[::-1]; b = ((U.T @ (S.R[c] @ e[S.dof[c], 0])) ** 2)[::-1]; g = 'full' if pc[c] > 1 - 1e-9 else 'cut'
        for n_, v in (('eta', a), ('true', b)): w = np.zeros(8); w[:7] = v[:7]; w[7] = v[7:].sum(); o[g + '_' + n_] += w
        L.append((a.sum() - b.sum(), c, a.sum(), b.sum(), a[:8].tolist(), (sg[::-1][:8] / sg[0]).tolist()))
    L.sort(reverse=True); tot = sum(v[0] for v in L); o = {k: v.tolist() for k, v in o.items()}; o['excess'] = tot; o['true'] = float(sum(v[3] for v in L)); o['top'] = [dict(leaf=c, pc=float(pc[c]), share=d / tot, eta=a, true=b, eta_by_rank=r, sig=s_) for d, c, a, b, r, s_ in L[:5]]; return o
def qrsolve(B, x):
    S = B.S
    if not hasattr(B, 'qr'):
        A = (B.Q @ sp.csr_matrix(sp.diags(B.w1[:, 0]) @ B.F - sp.diags(B.w[:, 0]) @ (B.others @ B.F)))[:, B.mk].toarray(); B.cn = np.sqrt((A * A).sum(0)); B.A1 = A / B.cn; B.qr = np.linalg.qr(B.A1); B.sv = np.linalg.svd(B.qr[1], compute_uv=False)
    r, t, p = B.loads(B.residual(x)[1]); a0 = B.w * r[S.idx]; q0 = B.Q @ a0; Qr, Rr = B.qr; z = -sl.solve_triangular(Rr, Qr.T @ q0)
    for _ in range(2): z = z - sl.solve_triangular(Rr, Qr.T @ (q0 + B.A1 @ z))
    mu = np.zeros((B.F.shape[1], q0.shape[1])); mu[B.mk] = z / B.cn[:, None]; tt = a0 + B.cor(mu); l2 = lambda a: np.sqrt((a * a).sum(0)); q = B.Q @ tt
    return l2(q), l2(B.scatter @ tt - r) / l2(r), np.abs(mu).max(), tt, t, np.abs(mu[B.mk] * B.cn[:, None]).max()
for NS, a in [(int(n), a) for a in sys.argv[3:] for n in sys.argv[2].split(',')]:
    t0 = time.time(); k, kw, m = spec(a); C = cases.build(k, **kw); B = mk(NS)(C.S); S = C.S; T = Truth(S, it=5); X = []; cases.iterate(C, lambda j, x: (X.append(x.copy()), j >= 24)[1], 25, B); u = B.M.f.U.diagonal()
    c0 = int(np.argmin(S.area)); o = dict(spec=a, NS=NS, tiny=C.info['tiny'], leaves=S.N, neg_piv=int((u <= 0).sum()), least_piv=float(u.min()), tiny_sig=[float(v) for v in B.sig[c0]], rows=[])
    for j in (4, 12, 24):
        x = X[j]; e = T.en(x - T.x); r2 = B(x); eq, sq, mm, tt, t, ms = qrsolve(B, x) if DOQR and NS == 3 else (np.nan * e, np.zeros(1), 0., B.loads(B.residual(x)[1])[1], B.loads(B.residual(x)[1])[1], 0.); cs = np.cumsum([0] + B.dims[:-1]); per = np.add.reduceat(((B.Q @ t) ** 2).sum(1), cs); perq = np.add.reduceat(((B.Q @ tt) ** 2).sum(1), cs); i = np.argsort(-perq)[:3]
        o['rows'].append(dict(step=j, built=(r2['E_raw'] / e).tolist(), void=r2['void'].tolist(), sum=float(r2['sum'].max()), norim=(norim(B, x) / e).tolist(), qr=(eq / e).tolist(), qr_sum=float(sq.max()), qr_mu=float(mm), qr_mu_scaled=float(ms), built_share_tiny=float(per[c0] / per.sum()), qr_share_top=(perq[i] / perq.sum()).tolist(), qr_top_pieces=S.area[i].tolist()))
        if j == 12: o['ranks'] = ranks(B, T, x, t, C.p.pc); o['worst'] = B.worst()[0]
    o['sv_tail'] = B.sv[-5:].tolist() if hasattr(B, 'sv') else []; o['csig'] = sorted(float(v) for v in np.linalg.svd(S.R[c0] @ B.Z[c0], compute_uv=False)); o['secs'] = time.time() - t0; wr(sys.argv[1], o)
    print(a, 'NS', NS, 'tiny', o['tiny'], 'piv', o['least_piv'], 'worst', o['worst'], 'sv tail', o['sv_tail'], 'secs', o['secs']); print('   smallest leaf energies', np.array(o['csig'])); R_ = o['ranks']; [print('   ', k_, np.array(R_[k_]) / R_['true']) for k_ in ('full_eta', 'full_true', 'cut_eta', 'cut_true')]; [print('    top', v['leaf'], 'pc %.2g share %.2g eta %.2g true %.2g' % (v['pc'], v['share'], v['eta'] / R_['true'], v['true'] / R_['true']), np.array(v['eta_by_rank'][:6]) / R_['true'], np.array(v['sig'][:6])) for v in R_['top']]
    for q in o['rows']: print('  ', q['step'], 'built', np.array(q['built']), q['void'], 'sum %.1e' % q['sum'], '| qr', np.array(q['qr']), 'sum %.1e' % q['qr_sum'], 'mu %.1e %.1e' % (q['qr_mu'], q['qr_mu_scaled']), '| tiny share built %.2g' % q['built_share_tiny'], 'qr top', np.array(q['qr_share_top']), np.array(q['qr_top_pieces']), flush=True)
