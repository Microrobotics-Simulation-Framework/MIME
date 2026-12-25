"""a split that enters where the coarse cells do not resolve the data (the 1-D stand-in for a level entering inside a film).
Data widths in cells: load wf, row datum wg.  Scan of the strength theta (all cells one theta) and a path.  args: out"""
import sys, json, numpy as np
from lev1d import Line, theta_of
N = 16; H = 1.0 / N; rec = []
for wfc, wgc in ((0.64, 1.6), (0.3, 0.6), (0.15, 0.3), (0.08, 0.15)):
    ln = Line(N); ln.widths = (wfc * H, wgc * H, 0.07)
    ref = Line(4 * N); ref.widths = ln.widths
    for X in (0.5, 0.5 + 0.13 * H, 0.5 + 0.31 * H, 0.5 + 0.5 * H, 0.5 + 0.77 * H):
        Fr = ref.step(X, np.ones(4 * N), 'hard')['F']
        ts = (0.0, 1e-6, 1e-3, 0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 0.999, 1.0)
        F = np.array([ln.step(X, np.full(N, t), 'fade')['F'] for t in ts])
        dF = np.diff(F); mono = bool((dF * np.sign(F[-1] - F[0]) >= -1e-15 * abs(F[0])).all())
        inside = bool((np.minimum(F[0], F[-1]) - 1e-15 <= F).all() and (F <= np.maximum(F[0], F[-1]) + 1e-15).all())
        r = dict(wf=wfc, wg=wgc, X=X, Fref=float(Fr), err0=float(F[0] / Fr - 1), err1=float(F[-1] / Fr - 1), jump=float((F[-1] - F[0]) / Fr), mono=mono, inside=inside,
                 worst=float(np.abs(F / Fr - 1).max()), F=F.tolist())
        rec.append(r)
        print('wf %.2f wg %.2f X %.4f  error unsplit %+.2e  split %+.2e  jump/F %+.2e  monotone %s  between the ends %s  worst error on the way %.2e' % (wfc, wgc, X, r['err0'], r['err1'], r['jump'], mono, inside, r['worst']), flush=True)
    # path: largest step of F a move of H/640, snap against fade (W = 1 cell and 1/4)
    for arm, kind, mode, Wc in (('snap', 'snap', 'hard', 1), ('fade W=1', 'ramp', 'fade', 1), ('fade W=1/4', 'ramp', 'fade', .25), ('smooth W=1', 'smooth', 'fade', 1)):
        dX = H / 640; Xs = 0.40 + dX * np.arange(int(round(3.2 * H / dX)) + 1)
        F = np.array([ln.step(X, theta_of(X, N, 1.5 * H, Wc * H, kind), mode)['F'] for X in Xs])
        r = dict(wf=wfc, wg=wgc, arm=arm, d1=float(np.abs(np.diff(F)).max() / np.abs(F).mean()), d2=float(np.abs(np.diff(F, 2)).max() / np.abs(F).mean()))
        rec.append(r)
        print('wf %.2f wg %.2f path %-11s largest change of F a move of 1/640 cell, over F: %.2e   second difference %.2e' % (wfc, wgc, arm, r['d1'], r['d2']), flush=True)
json.dump(rec, open(sys.argv[1], 'w'))
