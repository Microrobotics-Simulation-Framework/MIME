"""trap for two bodies: a thread at rest beside a moving disc; the thread's centre on a lattice line (or 0.13 cells off)"""
import sys, json, time, numpy as np, fresh, run, conv, bieq
run.case = fresh.case; out = sys.argv[1]
for r_, g2, th in ((.1, .3, 0.), (.05, .15, 0.), (.1, .1, .5), (.05, .6, -.3), (.02, .3, 0.)):
    p = dict(R=2., gap=1., r=r_, gap2=g2, th=th); q = fresh.shape(dict(kind='thread', par=p))[0][1].c; ref = None
    for K in (1, 2, 3):
        for off in (0., .13):
            H = .5**(K + 1); oy = float((q[1] / H) % 1.) * H + off * H; j = dict(tag='trap2', kind='thread', par=p, pose=[.3, oy, 0.], kw=dict(K_max=K)); r = dict(j)
            if ref is None: ref = bieq.two(*conv.scene(fresh.case(j)))
            R = np.array(ref['R'])
            try: U, L, i = run.bounds(j, chk=True); D = 1 / np.sqrt(np.diag(R)); r.update(U=np.diag(U).tolist(), L=np.diag(L).tolist(), RL=L.tolist(), least=float(np.linalg.eigvalsh(D[:, None] * (R - L) * D)[0]))
            except Exception as e: r['error'] = repr(e)[:200]
            r.update(R=R.tolist(), err=ref['err']); open(out, 'a').write(json.dumps(r) + '\n'); np.set_printoptions(precision=4, linewidth=200); print(r_, g2, th, K, off, r.get('error', ''), 'L/R-1', (np.array(r['L']) / np.diag(R) - 1) if 'L' in r else '', 'form least', r.get('least'), flush=True)
