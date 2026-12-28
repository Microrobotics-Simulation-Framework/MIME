"""python freshc.py SEED N: N drawn touching scenes, one a line"""
import sys, numpy as np
def draw(seed, n):
    r = np.random.default_rng(seed); lg = lambda a, b: '%.3g' % 10**r.uniform(a, b); K = ('pads', 'short', 'discs', 'discb', 'corner', 'post', 'ring', 'tilt', 'disc'); o = []
    for i in range(n):
        k = K[i % len(K)]; g = lg(-6, -1); m, m2 = lg(1, 6), lg(1, 6); o.append({'pads': lambda: f'pads:{g}:{m}:{r.uniform(-.6, 1.2):.3f}', 'short': lambda: f'short:{lg(-3.5, 0)}:{g}:{m}', 'discs': lambda: f'discs:{g}:{m}:{m2}', 'discb': lambda: f'discb:{g}:{m}:{m2}', 'corner': lambda: f'corner:{r.uniform(.15, 1.4):.3f}:{g}:{m}:{m2}', 'post': lambda: f'post:{g}:{m}', 'ring': lambda: f'ring:{g}:{m}', 'tilt': lambda: f'tilt:{lg(-4, -.8)}:{g}:{m}', 'disc': lambda: f'disc:{g}:{m}'}[k]())
    return o
if __name__ == '__main__': print('\n'.join(draw(int(sys.argv[1]), int(sys.argv[2]))))
