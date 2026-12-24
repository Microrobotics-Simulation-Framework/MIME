"""The failing poses: every patch of the one-weight cycle (S3C's dev.Gen2: surface psi + face patches) with its singular values, columns scaled to unit norm.
python f1.py POSE LEVELS [--doff dx,dy,dz (body and cavity moved, in own cells h0)] [--rsh i,j,k (region centres moved, in cells of level 0)] [--m M] [--r R] [--sad N]
dbg.py of S3C for any level count; one line a result into out/f1.log."""
import numpy as np, sys, time, json, argparse, fc, dev, dev2, poses, dg
from solve import cg
def build(pose, L, m=2., r=100., doff=(0, 0, 0), rsh=(0, 0, 0), h=2., ecc=3.9, bnd2=True):
    O, Dd = poses.poses(); off, d = O[pose] + h * np.array(doff, float), Dd[pose]; mid = O[pose] + (ecc + 3 + (4 - ecc) / 2) * d + h * np.array(rsh, float)
    reg = [(mid, m * h / 2**k) for k in range(1, L + 1)]; lk = [h] * (L + 1)
    S = fc.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1); S2 = fc.Rig(3, 7, ecc, off, d, h, reg, lk, r, 1, bnd=1) if bnd2 else None
    return S, S2
def segments(S, inv, faces=True):
    """(kind, level, anchor key or index) of every patch, in the order of fc.Rig.setup"""
    fp = dev.face_patches(S, inv) if faces else {}; seg = []
    for k in range(S.L, -1, -1):
        for kd in ('cell', 'star'): seg += [(kd, k, key) for key in fc.lat_patches(kd, S.n[k], S.sz[k], inv)[1]]
        seg += [('face', k, i) for i in range(len(fp.get(k, [])))]
    return seg
def colinfo(S, Gn):
    """for every generating column: (is psi, level, node index in half cells of its level from the region origin, component)"""
    slot = np.full(Gn.ngen, -1, np.int64); q = np.flatnonzero(Gn.inv >= 0); slot[Gn.inv[q]] = q; k = np.searchsorted(S.sz, slot, 'right') - 1
    return slot, k
def patch_sv(Dg, cn, p):
    A = Dg[:, p].toarray(); rows = np.flatnonzero(np.abs(A).sum(1) > 0); A = A[rows] / cn[p]
    if A.shape[0] < len(p): return np.zeros(len(p)), None, rows
    U, sv, Vt = np.linalg.svd(A, full_matrices=False); return sv, Vt, rows
def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--doff', default='0,0,0'); A('--rsh', default='0,0,0'); A('--m', type=float, default=2.); A('--r', type=float, default=100.)
    A('--sad', type=int, default=60); A('--show', type=int, default=5); A('--log', default='out/f1.log'); A('--json', default=''); A('--mode', type=int, default=0); A('--rep', type=int, default=1); A('--nosv', type=int, default=0); A('--outside', type=int, default=0); A('--gencg', type=int, default=0); A('--block', type=int, default=0); a = ap.parse_args(); f = a.log; t0 = time.time()
    fc.SLevel.rep = a.rep; J = dict(vars(a))
    S, S2 = build(a.pose, a.lev, a.m, a.r, [float(v) for v in a.doff.split(',')], [float(v) for v in a.rsh.split(',')]); Gn = dev2.gen(S, S2, a.outside, 1, a.block)
    dg.say(f, '== pose', a.pose, 'levels', a.lev, 'm', a.m, 'r', a.r, 'doff', a.doff, 'rsh', a.rsh, '| region origins', [list(map(int, o)) for o in S.o[1:]], 'n', S.n, 'ndof', S.ndof, 'psi', Gn.added, 'zero', Gn.nzero, 'check %.1e' % Gn.check,
           '| smallest piece / its leaf %.1e' % float((S.piv[:, 0] / np.array([(S.h0 / 2**K)**3 for K, x in S.leaf])).min()))
    rt = dev2.ratios(S, Gn); J.update(ratio_min=float(rt.min()) if len(rt) else None, ratio_b8=int((rt < 1e-8).sum()), ratio_b4=int((rt < 1e-4).sum()), ratio_b2=int((rt < 1e-2).sum()), npsi=int(len(rt)), outside=a.outside, npatch=int(S.S[0].np))
    dg.say(f, '  |psi| / |parent|: least %.1e; under 1e-8: %d, under 1e-4: %d, under 1e-2: %d of %d; patches %d' % (rt.min(), (rt < 1e-8).sum(), (rt < 1e-4).sum(), (rt < 1e-2).sum(), len(rt), S.S[0].np))
    l = S.S[0]; Dg = Gn.Dg; cn = np.sqrt(np.asarray(Dg.multiply(Dg).sum(0)).ravel()); seg = segments(S, Gn.inv) if not a.nosv else []; slot, ck = colinfo(S, Gn)
    lv2 = np.array([K for K, x in S2.leaf]); rel = S2.piv[:, 0] / (S.h0 / 2.**lv2)**3; ro = Dg.shape[0] - S2.nrow; r2leaf = np.empty(Dg.shape[0], np.int64)
    for e, (a_, b_) in enumerate(S2.rowof): r2leaf[a_:b_] = e
    r2leaf[ro:] = np.arange(S2.nrow) // 4
    J.update(origins=[list(map(int, o)) for o in S.o[1:]], n=S.n, ndof=S.ndof, nu=S.nu, psi=[int(v) for v in Gn.added], zero=Gn.nzero, check=Gn.check, piece_min_rel=float((S.piv[:, 0] / np.array([(S.h0 / 2**K)**3 for K, x in S.leaf])).min()), kinds={}, worst=[])
    sm = np.empty(l.np if not a.nosv else 0); svs = []
    for i in range(len(sm)):
        p = l.pidx[l.pptr[i]:l.pptr[i+1]]; sv, Vt, rows = patch_sv(Dg, cn, p); sm[i] = sv[-1] / sv[0] if sv[0] > 0 else 0.; svs.append(sv)
    for kd in ('cell', 'star', 'face'):
        for k in range(S.L + 1):
            q = np.array([i for i, s_ in enumerate(seg) if s_[0] == kd and s_[1] == k], int)
            if len(q): J['kinds']['%s%d' % (kd, k)] = dict(n=len(q), min=float(sm[q].min()), b8=int((sm[q] < 1e-8).sum()), b11=int((sm[q] < 1e-11).sum()), b13=int((sm[q] < 1e-13).sum()))
            if len(q): dg.say(f, '  %s patches level %d: n %4d  least scaled singular value: min %.1e  below 1e-8: %d  below 1e-11: %d  below 1e-13: %d' % (kd, k, len(q), sm[q].min(), (sm[q] < 1e-8).sum(), (sm[q] < 1e-11).sum(), (sm[q] < 1e-13).sum()))
    for i in np.argsort(sm)[:a.show]:
        p = l.pidx[l.pptr[i]:l.pptr[i+1]]; sv, Vt, rows = patch_sv(Dg, cn, p); lf = np.unique(r2leaf[rows]); psi = p >= S.nu
        dg.say(f, '  patch %d %s size %d | last singular values %s | columns by level %s psi %d | column norms %.1e to %.1e | leaves %d, their levels %s, smallest piece %.1e of its leaf, pieces under 1e-6: %d' % (
            i, seg[i], len(p), ' '.join('%.1e' % x for x in sv[-4:] / sv[0]), [int(((ck[p] == k) & ~psi).sum()) for k in range(S.L + 1)], psi.sum(), cn[p].min(), cn[p].max(), len(lf), sorted(set(lv2[lf].tolist())), rel[lf].min(), (rel[lf] < 1e-6).sum()))
        J['worst'].append(dict(kind=seg[i][0], level=int(seg[i][1]), size=int(len(p)), sv=[float(x) for x in sv[-4:] / sv[0]], psi=int(psi.sum()), col_min=float(cn[p].min()), col_max=float(cn[p].max()), leaves=int(len(lf)), piece_min=float(rel[lf].min()), pieces_under_1e6=int((rel[lf] < 1e-6).sum())))
        if Vt is not None and sm[i] < 1e-8:
            v = Vt[-1]; o = np.argsort(-np.abs(v))[:8]
            dg.say(f, '     null vector: entries above 0.01: %d of %d, psi share %.3f; largest: ' % ((np.abs(v) > .01).sum(), len(v), (v[psi]**2).sum()) + '; '.join('%s L%d %s c%d %+.2f |col| %.0e' % ('psi' if psi[j] else 'fn', ck[p[j]], (np.array(np.unravel_index((slot[p[j]] - S.sz[ck[p[j]]]) // 3, S.sh[ck[p[j]]])) - 1).tolist(), (slot[p[j]] - S.sz[ck[p[j]]]) % 3, v[j], cn[p[j]]) for j in o))
    rng = poses.load_rng(a.pose); nk = S.Dh.shape[0] - S.nrow; xi = np.zeros(S.Dh.shape[0]); xi[:nk] = rng.standard_normal(nk); br = S.Dht @ xi
    J['sv_min'] = float(sm.min()) if len(sm) else None
    if a.gencg:
        xg = np.zeros(Dg.shape[0]); xg[:Dg.shape[0] - S.nrow] = np.random.default_rng(7).standard_normal(Dg.shape[0] - S.nrow); bg = Dg.T @ xg; Dgt = Dg.T.tocsr()
        try: x, it, kap, hist = cg(lambda y: Dgt @ (Dg @ y), S.cycle, bg, maxit=40); res = 'CG %d condition %.4g last %.1e' % (it, kap, hist[-1]); J['gencg'] = dict(it=it, cond=float(kap), last=float(hist[-1]))
        except Exception as e: res = 'CG failed ' + type(e).__name__; J['gencg'] = res
        dg.say(f, '  cycle in the generating coordinates (no map back):', res)
    try: x, it, kap, hist = cg(S.H, Gn.cycle, br, maxit=40); tr = float(np.linalg.norm(br - S.H(x)) / np.linalg.norm(br)); res = 'CG %d condition %.4g last %.1e true %.1e' % (it, kap, hist[-1], tr); J['cg'] = dict(it=it, cond=float(kap), last=float(hist[-1]), true=tr)
    except Exception as e: res = 'CG failed ' + type(e).__name__; J['cg'] = res
    dg.say(f, '  cycle:', res)
    def save():
        if a.json: json.dump(J, open(a.json, 'w'), indent=0)
    save()
    if a.mode:
        try:
            e = dg.mode(S, br, a.mode, f, Gn.cycle); dg.anatomy(S, e, f); y = S.Dh @ e; en = np.array([y[a_:b_] @ y[a_:b_] for a_, b_ in S.rowof]); en /= en.sum(); o = np.argsort(-en); lvS = np.array([K for K, x in S.leaf]); relS = S.piv[:, 0] / (S.h0 / 2.**lvS)**3
            J['mode'] = dict(leaves_for_half=int(np.searchsorted(np.cumsum(en[o]), .5) + 1), leaves_for_90=int(np.searchsorted(np.cumsum(en[o]), .9) + 1), by_level=[float(en[lvS == k].sum()) for k in range(S.L + 1)], top=[dict(share=float(en[q]), level=int(lvS[q]), piece=float(relS[q]), cell=[int(v) for v in np.array(S.leaf[q][1]) - S.o[lvS[q]]]) for q in o[:6]])
            dg.say(f, '   mode: leaves for half the energy %d, for 90 %%: %d; top leaves (share, level, piece, cell in its region): ' % (J['mode']['leaves_for_half'], J['mode']['leaves_for_90']) + '; '.join('%.3f L%d %.1e %s' % (t_['share'], t_['level'], t_['piece'], t_['cell']) for t_ in J['mode']['top']))
        except Exception as e: J['mode'] = 'failed ' + type(e).__name__
        save()
    if a.sad:
        S.metric()
        try: x, it, hist, tr = S.saddle(Gn.cycle, S.rhs(), a.sad); res = 'saddle (load) steps %d, MINRES residual %.1e, TRUE residual %.1e' % (it, hist[-1], tr)
        except Exception as e: res = 'saddle failed ' + type(e).__name__
        dg.say(f, '  ' + res, '| %.0f s' % (time.time() - t0)); J['sad'] = res; save()
if __name__ == '__main__': main()
