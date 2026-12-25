"""flat films thinner and thinner, cells of three gaps at the rims"""
from pt2 import *
def film(g):
    th = .6; u = np.array([np.cos(th), np.sin(th)]); v = np.array([-u[1], u[0]]); c = np.array([.11, -.07]); L = 1.2; b = [box(c+v*(g+.6)/2, L, .6, th), box(c-v*(g+.5)/2, L, .5, th)]; R, I = refs(b, (.5,))[0]; M = np.array([[*v, 0, 0, 0, 0], [*u, 0, 0, 0, 0]]).T
    s = [Src(lev(.3), q) for q in b]+[Src(lev(3*g), p=c+e*u*L/2) for e in (-1, 1)]
    for i in range(2):
        o = O+np.random.default_rng([3, i]).uniform(-.5, .5, 2)
        for ng in (5, 7, 9, 12, 16):
            for nm in ('all', 'xown'): out(test='flat', g=g, i=i, ng=ng, form=nm, law=float(R[1:2, 1:2].sum()), **one_(b, s, M, o, R, I, nm, ng))
if __name__ == '__main__':
    for x in sys.argv[1:]:
        try: film(float(x))
        except Exception: out(arg=x, bad=traceback.format_exc()[-300:])
