"""L0: enclosure against the bench's reference, all open scenes; and dense steps with an old flow"""
import sys, time, json, traceback, numpy as np, mscene as ms, mref, encl
O = ms.openset(); q = float(sys.argv[1]); names = sys.argv[2:] or [k for k, s in O.items() if all(x['n'] == 1 for x in [s['fluid']]+[b['mat'] for b in s['bodies']])]
for a in names:
    t = time.time(); sc = O[a]
    try:
        e = encl.Enc(sc, q).run(); g = np.diag(e.gap)/np.abs(np.diag(e.Eup)); r = mref.Ref(sc, .7); m = e.m; hi = -2*np.diag(e.Elo)[:m]; lo = -2*np.diag(e.Eup)[:m]; P = np.diag(r.Pm); out = np.maximum(P/hi-1, 1-P/lo).max() if m else 0
        print(a, 'tri', e.nt, 'gap max %.2e min %.2e' % (np.nanmax(g), np.nanmin(g)), 'order %.1e' % (np.linalg.eigvalsh((e.gap+e.gap.T)/2)[0]/abs(np.diag(e.Eup)).max()), 'ref out %.2e' % out, 'jump %.0e div %.0e res %.0e %.0e' % (e.jump, e.divres, e.res_a, e.res_b), 'sec %.0f' % (time.time()-t), flush=True)
    except Exception: print(a, 'CRASH', traceback.format_exc()[-500:], flush=True)
