"""why.py SCENE t=.7: at the step ending at t switch the function that changes the NEXT step's force most; then give the next step the switched flow in one role at a time: momentum it starts with, speed it carries by, set of functions it starts from"""
import sys, numpy as np, sc, jm, scipy.sparse as sp
def main(a):
    o = dict(v.split('=') for v in a[1:]); t = float(o.pop('t', .7)); dt = float(o.pop('dt', .05)); hold = np.array([float(v) for v in o.pop('hold', '22,24').split(',')]); top = int(o.pop('top', 3)); d = sc.load(a[0]); s, p, r, _ = sc.form(d, o); G = jm.Go(s, dt, p, r); G.run(t - dt); P = G.prep(G.st); base, new = G.fin(G.st, P); rat = P['d'][G.may] / (s.tau * G.alone[G.may]); L = []
    P2 = G.prep(new); b2, n2 = G.fin(new, P2); v = lambda q: np.round(100 * jm.size(q['F'] - b2['F'], hold), 4)
    for k in np.flatnonzero((rat > 1 / 3) & (rat < 3)): i = G.may[k]; q, sq = G.fin(G.st, P, np.setxor1d(new['act'], [i])); dx = sq['x'] - new['x']; L.append((dx @ (P['M1'] @ dx) / 2, i, rat[k], sq, q))
    for e, i, ra, sq, q in sorted(L, key=lambda v: -v[0])[:top]:
        full, z2 = G.fin(sq, G.prep(sq)); mo, _ = G.fin(dict(new, x=sq['x']), P2); mo2, _ = G.fin(dict(new, x=sq['x'], act=np.union1d(sq['act'], new['act'])), P2); ca, _ = G.fin(new, G.prep(dict(new, x=sq['x'], xo=sq['xo']))); se, _ = G.fin(new, P2, act=np.union1d(new['act'], sq['act'])); dx = sq['x'] - new['x']; c = P['M1'] @ dx
        print(a, 't %.3f' % t, jm.who(s, i), 'mass/cut %.2f' % ra, 'was %s' % ('on' if i in new['act'] else 'off'), 'energy of the change / of the flow %.1e' % (e / base['E']), 'in the step', np.round(100 * jm.size(q['F'] - base['F'], hold), 4), '| next: all', v(full), 'momentum', v(mo2), 'carrying speed', v(ca), 'set', v(se), 'stage 1, 2:', np.round(100 * jm.size(full['F1'] - b2['F1'], hold), 4), np.round(100 * jm.size(full['F'] - full['F1'] - b2['F'] + b2['F1'], hold), 4), flush=True)
main(sys.argv[1:])
