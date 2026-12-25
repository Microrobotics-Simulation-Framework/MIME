"""references with longer first panels where the default start has too many (a thin round body beside a large one).  python refb.py OUT SEED case ...: two starts, their change is the error"""
import sys, json, numpy as np, sets3, conv, bie
H = sets3.draw(int(sys.argv[2], 0))
for c in map(int, sys.argv[3:]):
    C, cen = conv.scene(sets3.case(H[c])); V = []
    for f in (6., 4., 2.5):
        n = len(bie.start(C, fac=f)) * bie.P; print(c, f, n, flush=True)
        if n < 6500: R, i = bie.resistance(C, cen, nmax=7000, rounds=7, fac=f, tol=1e-9); V.append((R, i)); print(np.diag(R), i['asym'], i['change'], flush=True)
    R, i = V[-1]; e = np.maximum(abs(np.diag(V[-2][0]) / np.diag(R) - 1), np.maximum(i['change'], i['asym'])); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, what='E', R=(.5 * (R + R.T)).tolist(), err=e.tolist(), wall=0, peak=0)) + '\n'); print(e, flush=True)
