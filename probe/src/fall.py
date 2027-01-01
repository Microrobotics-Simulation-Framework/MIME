"""fall.py: a disc falling in a tall still box, 2 x 6, diameter .25, density 1.25 in 1, viscosity .1, weight 9.81 (the published case).  python fall.py STEP H T OUT.json [turn=0]. Only change: the push is steady."""
import sys, json, numpy as np
import free as _sent_along, march                    # named so that the files travel with this one
src = open(free_ := __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'free.py')).read(); old = "I = lambda t: (lambda z: Tp*(3*z*z-2*z**3))(min(max(t/Tp, 0.), 1.))"; assert src.count(old) == 1
import types; free = types.ModuleType('free_steady'); free.__file__ = free_; exec(compile(src.replace(old, "I = lambda t: t"), free_, 'exec'), free.__dict__)
dt, H, T = map(float, sys.argv[1:4]); o = dict(z.split('=') for z in sys.argv[5:]); A = np.pi*.125**2
d = dict(room=[2., 6.], mu=.1, rho=1., bodies=[dict(R=.125)], q0=[[1., 4., float(o.get('turn', .1))]], T=T, move=dict(kind='free', density_ratio=[1.25], push_per_density=[[0, -.25*9.81*A, 0]], push_time=1.))
r, S = free.run(d, 1., dt, H, 2, out=sys.argv[4]); r.update(args=sys.argv[1:]); json.dump(r, open(sys.argv[4], 'w'))
