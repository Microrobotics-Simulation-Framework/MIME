import sys, json
from pts import *
from five import make
out = open(sys.argv[1], 'a')
for t in sys.argv[2:]:
    k, mu = t.split(':'); mu = float(mu); sc = make('bent', ['0', '.5', mu, '4', '1'], 1.) if k == 'bent' else Scene([Body(boxshape(1.6, 1.2), Rigid((4.2, 3.05), .2), mu)]); L = allloads(sc)[:3]; x, w, lab = fixedpts(sc, 8); sc.assemble(x, w, lab, L); r = dict(task=t); Ps = {}
    for reg in (1e-15, 1e-13, 1e-11, 1e-9):
        try: sc.solve(reg); Ps[reg] = np.diag(sc.P).copy(); r['res%g' % reg] = float('%.1g' % sc.res)
        except la.LinAlgError: Ps[reg] = np.full(len(L), np.nan)
    sc.solve(1e-9); e = la.eigvalsh(sc.A); r.update(n=sc.nlive, small=[float('%.1g' % v) for v in e[:4]], under=[int((e < z).sum()) for z in (1e-15, 1e-13, 1e-11, 1e-9)])
    R = None                                        # QR of the rows, chunk by chunk
    for q in np.array_split(np.arange(len(x)), len(x)//1500+1):
        gx, gy, xx, xy, yy, _ = sc.rows(x[q]); a = np.sqrt(w[q]*np.where(lab[q] == 1, mu, 1.)); A = np.vstack([(sp.diags(2*a)@xy).toarray(), (sp.diags(a)@(yy-xx)).toarray()])[:, sc.live]*sc.d; R = la.qr(A if R is None else np.vstack([R, A]), mode='r', check_finite=False)[0][:sc.nlive]
    # min 1/2|R c|^2 - b.c -> |R^-T b|^2, by singular values with nothing dropped but the exact zeros
    U, S, Vt = la.svd(R); y = (Vt@sc.B); r['sv'] = [float('%.1g' % (v*v)) for v in S[-4:]]
    for cut in (1e-8, 1e-10, 1e-12, 1e-14): m = S > cut*S[0]; P = ((y[m]/S[m, None])**2).sum(0); r['qr%g' % cut] = P.tolist(); J = P
    for g, P in Ps.items(): r['reg%g' % g] = (100*(P/np.array(r['qr1e-12'])-1)).round(4).tolist()
    print(json.dumps(r), flush=True); out.write(json.dumps(r)+'\n'); out.flush()
