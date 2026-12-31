"""grad.py key=value: is the map start places -> end places (places solved inside the step) smooth? The state before the step of the meeting is kept; one start place is shifted by +-e; differences over a ladder of e,
against the rule for hidden answers: d end / d start = -(dr/d end)^-1 dr/d start, both slopes of the force left r by differences WITHOUT solving. at: how many steps are marched before"""
import sys, numpy as np, meet as k
o = dict(v.split('=') for v in sys.argv[1:]); g = lambda a, d: type(d)(o.get(a, d)); S, c, V = k.scene(o.get('scene', 'un'), g('H', .5), g('rho', 100.)); dt = g('dt', .05); rule = o.get('rule', 'end'); at = g('at', 4)
O, st, _ = k.march(S, dt, at * dt, c, V, rule, mode='full', keep=True); z = np.zeros(3 * S.nbod)
def shifted(j, e): c = st['c'].copy(); c.reshape(-1)[j] += e; M0 = S.assemble(c, False)[0]; return dict(st, c=c, M0=k.sp.csr_matrix(M0), K=None)
def end(j, e, c1=None): o = k.solve(k.Step(S, shifted(j, e), dt, z, rule), tol=1e-10, c1=c1, mode='full'); return o
o0 = end(0, 0.); print(sys.argv[1:], 'gap before %.4e after %.4e, solves %d' % (k.gaps(S, st['c']).min(), k.gaps(S, o0['c']).min(), o0['its']), flush=True); n = 3 * S.nbod; r = lambda j, e, c1: k.Step(S, shifted(j, e), dt, z, rule)(c1, False)['r']; J = np.zeros((n, n)); e = 1e-6
#ev = np.linalg.eigvals(o0['J'] if 'J' in o0 else np.eye(1)).real
for j in range(n): d = np.zeros(n); d[j] = e; d = d.reshape(-1, 3); J[:, j] = (r(0, 0., o0['c'] + d) - r(0, 0., o0['c'] - d)) / 2 / e
print('slope of the force left by the end places: least, largest eigenvalue', *['%.3e' % v for v in np.sort(np.linalg.eigvals(J).real)[[0, -1]]], flush=True)
for j in (0, 1, 2):
    q = -np.linalg.solve(J, (r(j, e, o0['c']) - r(j, -e, o0['c'])) / 2 / e); p = lambda D: (k.gaps(S, o0['c'] + 1e-6 * D.reshape(-1, 3)).min() - k.gaps(S, o0['c'] - 1e-6 * D.reshape(-1, 3)).min()) / 2e-6
    print('start place', j, 'by the rule: end places', q.round(6), 'least gap %.6f' % p(q), flush=True)
    for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        a, b = end(j, h, o0['c'] + h * q.reshape(-1, 3)), end(j, -h, o0['c'] - h * q.reshape(-1, 3)); D = (a['c'] - b['c']).ravel() / 2 / h; print('   e %.0e: off the rule %.1e (largest entry %.2f), gap slope %.6f, functions %d %d, solves %d %d' % (h, abs(D - q).max(), abs(q).max(), p(D), len(a['new']), len(b['new']), a['its'], b['its']), flush=True)
