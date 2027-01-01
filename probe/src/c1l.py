"""c1l.py H LINES OUT [s0 window places]: build 1 on R10JU3's corner lines (scene C1, FLAGSHIP, step .05): after 12 (odd line) or 6 (even) steps every place of a line is one step from the same old flow; the disc and box led off along the told path, each turned at random. Same draws, same places.
fifth: largest fifth difference, % of the largest force (a single place out by J reads 10 J, a jump 6 J). planted: the same with a jump of .05 %; planted1: one place out by .05 %. lost: area by the sums less the exact one."""
import sys, json, time, numpy as np
import march as mc, step as st, rem
H = float(sys.argv[1]); L = eval(sys.argv[2]); d = json.load(open('fresh.json'))['C1']; q0, V0 = np.array(d['q0'], float), np.array(d['move']['V'], float); dt = .05; nb = len(q0)
P, V = (lambda t: q0+mc.ramp(t)[0]*V0), (lambda t: mc.ramp(t)[1]*V0); win, M = .002, 12; s1 = None; rm = []; R = []; T0 = time.time()
if len(sys.argv) > 4: s1, win, M = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
F = mc.build(d, H, d['rho']['FLAGSHIP']); S = st.Sim(F, q0, [True]*nb, 2); ns = {12 if l % 2 else 6 for l in L}; keep = {}
for k in range(max(ns)):
    t0 = k*dt; S.step(dt, P(t0+dt), V(t0+dt), lambda s: (P(t0+s*dt).ravel(), V(t0+s*dt).ravel())); S.accept()
    if k+1 in ns: keep[k+1] = dict(S.__dict__)
print('march solves', rem.take()); print('marched', F.n, '%.0f s' % (time.time()-T0), flush=True)
for l in L:
    g = np.random.default_rng(100+l); way = g.normal(size=(nb, 3)); way /= abs(way).max(); way[:, :2] *= .7; s0 = g.uniform(-.3, .3)*.05; s0 = s0 if s1 is None else s1; n = 12 if l % 2 else 6; t0 = n*dt; v = V(t0+dt); u = np.zeros((nb, 3)); u[:, :2] = v[:, :2]/max(abs(v[:, :2]).max(), 1e-9); u[:, 2] = way[:, 2]; lost = []; rm.clear()
    def force(e):
        S.__dict__.update(keep[n]); p = lambda s: P(t0+s*dt)+e*s*u; w = lambda s: V(t0+s*dt)+e*u/dt
        f = S.step(dt, p(1), w(1), lambda s: (p(s).ravel(), w(s).ravel()))[0]; lost.append(float(F.lost)); rm.append(rem.take()); return f.ravel()
    x = s0+win*np.arange(M+1)/M; Y = np.array([force(z) for z in x]); sz = max(np.hypot(Y[:, 3*i], Y[:, 3*i+1]).max() for i in range(nb)); rad = [b['R'] if 'R' in b else max(b['box'])/2 for b in d['bodies']]; Y = 100*Y*np.array([w for r in rad for w in (1, 1, 1/r)])/sz
    top = lambda Y: float(abs(np.diff(Y, 5, axis=0)).max()); B = Y.copy(); B[M//2:] += .05; C = Y.copy(); C[M//2] += .05
    R.append(dict(line=l, march=n, H=H, s0=s0, win=win, places=M+1, size=float(sz), fifth=top(Y), planted=top(B), planted1=top(C), change=float(np.ptp(Y, 0).max()), lost=lost, rem=list(rm), Y=Y.tolist())); print({a: b for a, b in R[-1].items() if a not in ('Y', 'lost', 'rem')}, 'area off %.1e' % max(map(abs, lost)), 'solves', {q: '%.1e' % max(z[q] for z in rm) for q in rm[0]}, '%.0f s' % (time.time()-T0), flush=True); json.dump(R, open(sys.argv[3], 'w'))
