"""series: disc 1 passes disc 0 (pass), or both are shifted together over the room's cells (shift). arms: clean, flip (owner of the overlap changes half way), kill (one ring function of disc 1 near the film dropped half way)"""
import sys, numpy as np
from g2 import *
form, nt, ne, h, mode, arm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]; c = float(sys.argv[7]) if len(sys.argv) > 7 else h; F3 = form == 'F3'
P = Prob([Disc(RR, 1.2 if F3 else .2, nt, ne, b0=.2 if F3 else .5, grow=1.14 if F3 else 1.) for _ in 'ab'], h, form=form, sub=8 if F3 else 1, ql=10 if F3 else 5); n = 48; u = (np.arange(n)-n/2+.5)/32*c; R = []
for i, v in enumerate(u):
    late = i >= n//2
    if arm == 'flip': P.owner = int(late)
    if arm == 'own': P.owner = 0
    if arm == 'kill' and late: j = int(round((np.pi*1.75+0.)/(2*np.pi)*nt)); P.kill[P.off[1]+(j % nt)*(ne+3)+2] = True
    p = pair(v) if mode == 'pass' else pair(0., shift=v*np.array([1., 1.])) if mode == 'shift' else pair(0., shift=(v, 0.)); R.append(resist(P, p, (0., 2000., 20000.))); print(i, P.nroom, flush=True) if i % 12 == 0 else None
R = np.array(R); np.save('s_%s_%d_%d_%g_%s_%s_%g.npy' % (form, nt, ne, h, mode, arm, c), R)
for p, nm in enumerate(('REST', 'FLAG', 'HARD')):
    o = []
    for k in ('slide', 'press', 'turn', 'hslide', 'hpress', 'hturn'):
        F = np.array([read(x[p])[k] for x in R]); F = F if k in ('turn', 'hturn') else np.c_[F@NN, F@TT]; sc = abs(read(R[n//2][p])[k]).max() if k in ('turn', 'hturn') else None
        for q in range(F.shape[1]): f = F[:, q]; d = np.abs(np.diff(f, 4))/3; d3 = np.abs(np.diff(f, 4)); o.append('%s%s %.3g jump<%.1e mid %.1e wob %.1e' % (k, 'nt'[q] if F.shape[1] > 1 else '', f[n//2], d.max()/abs(f).max(), d[n//2-3:n//2].max()/abs(f).max(), (f-np.polyval(np.polyfit(u, f, 3), u)).std()/abs(f).max()))
    print(nm, ' | '.join(o))
