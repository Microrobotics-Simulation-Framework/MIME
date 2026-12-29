"""python gen.py SEED : 30 fresh scenes, three of each kind; gaps .1 to 1e-6 spread evenly in the exponent (one third of the range each), stiffness 30 to 1e4 (one body in five 1e6)"""
import sys, numpy as np
def draw(seed):
    r = np.random.default_rng(seed); out = []; g = lambda k: '%.3g' % 10**r.uniform(*[(-2.7, -1), (-4.3, -2.7), (-6, -4.3)][k]); m = lambda: '%.3g' % (1e6 if r.random() < .2 else 10**r.uniform(1.5, 4)); u = lambda a, b: '%.3g' % r.uniform(a, b); lg = lambda a, b: '%.3g' % 10**r.uniform(a, b)
    for k in range(3):
        G = g(k); out += [['duo', g(k), m(), m(), u(-.9, .9)], ['rr', g(k), m(), m(), u(-1.2, 1.2)], ['wedge', g(k), m(), m(), u(-.25, .25)], ['tee', G, m(), m(), m(), '%.3g' % (float(G)*10**r.uniform(-.5, .5))], ['tri', g(k), m(), m(), m()], ['wave', g(k), m(), m(), lg(-2, -.8)], ['lean', g(k), m(), m(), lg(-3.5, -.7)], ['pass', g(k), m(), m(), '%.3g' % (r.choice([-1, 1])*10**r.uniform(-4, -1))], ['edge', g(k), m(), m(), u(-.1, .1)], ['cup', g(k), m()]]
    return [':'.join(z) for z in out]
if __name__ == '__main__': print('\n'.join(draw(int(sys.argv[1]))))
