"""Fresh hollow bodies: python fresh2.py OUT SEED FIRST LAST. Slotted blocks: 1 or 2 slots, width .01 to .5, any place and depth; every other scene in dense water. Same lines and read-outs as fresh.py"""
import fresh
from fresh import *
def make(seed, n, f=1.):
    r = np.random.default_rng([seed, n]); A, H = r.uniform(1.4, 2.4), r.uniform(.8, 1.4); k = 1+(n % 3 == 2); P = [[-A/2, -H/2], [A/2, -H/2], [A/2, H/2]]; w = 10**r.uniform(-2, -.3, k); c = np.sort(r.uniform(-A/2+.35, A/2-.35, k))
    if k == 2 and c[1]-c[0] < w.sum()/2+.15: c = np.array([-A/4, A/4]); w = np.minimum(w, A/4)
    for c_, w_ in zip(c[::-1], w[::-1]): w_ = min(w_, 2*(A/2-abs(c_)-.12)); y = H/2-r.uniform(.3, .8)*H; P += [[c_+w_/2, H/2], [c_+w_/2, y], [c_-w_/2, y], [c_-w_/2, H/2]]
    P += [[-A/2, H/2]]; rho = 10**r.uniform(2, 4) if n % 2 else 0.; mu = 10**r.uniform(0, 6); C = np.array([4.2, 3.05])+r.uniform(-.2, .2, 2); off = tuple(r.uniform(0, 1, 2))
    return FScene([Foot(Shape(P), Rigid(C, r.uniform(0, 6.28)), mu, hb=.5*f, loc=f)], h=f, rho=rho, off=off), dict(kind=k+3, gap=float(w.min()), mu=[float('%.3g' % mu)], rho=float('%.3g' % rho))
fresh.make = make
if __name__ == '__main__': exec(open(fresh.__file__).read().split("if __name__ == '__main__':")[1].replace('\n    ', '\n'))
