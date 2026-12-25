"""diag.py out.jsonl fam:i ..: solver under test and direct solve disagree: which one is wrong? No third solver is trusted: with e = x_s - x_d and both in the rows,
the energy functional falls by |Re|^2/2 towards the right one: (b - K x_d).e = |Re|^2 if x_s is right, (b - K x_s).e = -|Re|^2 if x_d is right."""
import sys, json, numpy as np
import score, score2, cnt, rigs
def go(out, cid):
    fam, i = cid.split(':'); rig, pl, H, words = rigs.scene(fam, i); s = score2.setup(rig, pl, H); n = s.n; o = dict(case=cid, words=words, graph_fail=s.graph_fail, short=[a['short'] for a in s.info], strip_short=s.strip_short, sv=[a['sv'] for a in s.info], smin=[a['smin'] for a in s.info])
    Q0, _ = s.coarse(); cy = [cnt.Cyc(s, T['cells']) for T in s.T]; L = [cnt.look(s, t, c, .4) for t, c in enumerate(cy)]; ex = [l[2] for l in L]; Q1, _ = s.coarse(True, ex)
    def Mc(r):
        x = np.zeros_like(r)
        for c in cy: u, v = c.solve(r, 1); x[u] += v
        return x
    M = lambda r: (lambda z: (lambda y: z + y - Q1(s.K(y)))(Mc(r - s.K(z))))(Q1(r)); lo = .4 / 1.5; k0 = int(s.onleaf.max()); N = cnt.steps(lo, k0)
    c = np.random.default_rng([rigs.SEED, 77, int(i)]); c.standard_normal(3); c = c.standard_normal((s.R.shape[0], 1)); b = s.RT @ c; b0 = b.copy(); gr = s.gr
    strip = lambda b: b - s.G.T @ s.dc.pj(s.gr.read((b.T / s.sc).T)) if s.gr else b
    xs, _ = score.cheb(s, M, lo, k0, 2 * N, strip(b))
    s.gr = None; xn, _ = score.cheb(s, M, lo, k0, 2 * N, b); s.gr = gr                # the same solver without reading the multiplier
    n0 = float(np.linalg.norm(s.R @ xs)); o['norm'] = n0; o['with_without_reading'] = float(np.linalg.norm(s.R @ (xs - xn)) / n0); V, sv = score2.small(s); o['near'] = sv
    for name, D in (('direct', score.Direct(s.R, s.Gn)), ('direct2', score2.Direct2(s.R, s.Gn))):
        xd = D(b0); hist = D.hist
        for who, x in (('s', xs), ('n', xn)):
            e = x - xd; E = float(np.linalg.norm(s.R @ e)); Rd, Rs = s.R @ xd, s.R @ x; q = dict(diff=E / n0, d_right=float(((c - Rs) * (s.R @ e)).sum() / E**2), s_right=float(((c - Rd) * (s.R @ e)).sum() / E**2), rows_s=float(abs(s.Gn @ x).max()), rows_d=float(abs(s.Gn @ xd).max()), xmax=float(abs(xd).max()), Re=float(abs(s.Gn @ e).max()), hist=hist[-3:])
            o['J_%s_%s' % (name, who)] = [float(.5 * (s.R @ x)[:, 0] @ (s.R @ x)[:, 0] - c[:, 0] @ (s.R @ x)[:, 0]) / n0**2, float(.5 * Rd[:, 0] @ Rd[:, 0] - c[:, 0] @ Rd[:, 0]) / n0**2]; w = np.array([np.linalg.norm(s.R[s.l.off[a]:s.l.off[a + 1]] @ e) for a in range(s.nl)])**2; k = np.argsort(-w)[:6]; q['where'] = [(s.dc.leaves[a].I, float(s.dc.leaves[a].vol), float(w[a] / w.sum())) for a in k]; r = abs((s.Gn @ e)[:, 0]); j = np.argsort(-r)[:4]; q['rows_where'] = [(int(a // 4), int(a % 4), float(r[a]), float(s.dc.leaves[a // 4].vol)) for a in j]; o[name + '_' + who] = q
            if hasattr(D, 'W') and len(D.W): q['weak_s'] = (D.W @ (s.Gn @ x))[:, 0].tolist(); q['weak_d'] = (D.W @ (s.Gn @ xd))[:, 0].tolist()
            if hasattr(D, 'f'): q['flux_s'], q['flux_d'] = float((D.f @ x)[0, 0]), float((D.f @ xd)[0, 0])
            # what the slip in the rows is worth: least energy that mends it
            fix = score2.score.Direct.__call__(D, np.zeros_like(b0), -(s.Gn @ x)) if name == 'direct' else D(np.zeros_like(b0), -(s.Gn @ x)); q['mend'] = float(np.linalg.norm(s.R @ fix) / n0); fx = D(np.zeros_like(b0), -(s.Gn @ xd)); q['mend_d'] = float(np.linalg.norm(s.R @ fx) / n0)
    print(json.dumps(o, default=str, indent=1), flush=True); open(out, 'a').write(json.dumps(o, default=str) + '\n')
if __name__ == "__main__":
  for c in sys.argv[2:]:
    try: go(sys.argv[1], c)
    except Exception as E: import traceback; traceback.print_exc()
