"""Whose is the lost area? A box outline of straight sides moved by one known volume-keeping flow (curl of sin x sin y) with the middle map and with exact paths; side lengths halved. Also the matter's own volume by the map's slope"""
import numpy as np, carry as Ca, leanb as L, flow as Fl
from runs import rect
u = lambda X: 2.*np.stack([np.sin(1.1*X[:, 0])*np.cos(1.3*X[:, 1])*1.3, -1.1*np.cos(1.1*X[:, 0])*np.sin(1.3*X[:, 1])], 1)
for ns in (.4, .2, .1, .05, .025):
    P = rect(.7, .45, ns, np.array([1.3, .9]), 0.); M = P.copy(); E = P.copy()
    for i in range(4): M = Ca.foot(M, u, -.05)[0]
    for i in range(400):
        g = .2/400; a = u(E); b = u(E+g/2*a); c = u(E+g/2*b); d = u(E+g*c); E = E+g/6*(a+2*b+2*c+d)
    print('sides %.3f area lost: middle map %.4f %%, exact paths %.4f %%' % (ns, 100*(L.area(M)/L.area(P)-1), 100*(L.area(E)/L.area(P)-1)))
J = Ca.slope(Fl.slopes(u, P), .05); print('volume of the matter itself by the map, worst: %.1e' % np.abs(np.linalg.det(J)-1).max())
