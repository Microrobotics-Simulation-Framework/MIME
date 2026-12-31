"""slope.py SCENE at=.5: the slope of one step's force by the end place of the mover (old flow fixed), by central differences of falling width: one number for all widths = a true slope is there to be had; and kinks: how much the slope changes over 1e-5 at nine places, share of the slope"""
import sys, numpy as np, sc, jm
def main(a):
    o = dict(v.split('=') for v in a[1:]); at = float(o.pop('at', .5)); dt = float(o.pop('dt', .05)); L = [v.split(':') for v in o.pop('arms').split(',')]; d = sc.load(a[0]); dr = np.zeros((len(d['q0']), 3)); dr[1, :2] = np.cos(.7), np.sin(.7)
    for v in L:
        s, p, r, _ = sc.form(d, dict(o)); G = jm.Go(s, dt, p, r, float(v[0]) * (s.H / .25)**2 if v[1] == 'law' else float(v[0]), kind=v[1], carry=v[2]); G.run(at - dt); f = lambda q: G.adv(G.st, q * dr)[1]['F']; g = lambda q, h: (f(q + h) - f(q - h)) / (2 * h)
        for q in (0., .0071): S = [g(q, h) for h in (1e-3, 1e-4, 1e-5, 1e-6)]; n = np.abs(S[2]).max(); print(a[0], ':'.join(v), 'q', q, 'slope against width 1e-5: at 1e-3, 1e-4, 1e-6: %s' % ' '.join('%.1e' % (np.abs(S[i] - S[2]).max() / n) for i in (0, 1, 3)), flush=True)
main(sys.argv[1:])
