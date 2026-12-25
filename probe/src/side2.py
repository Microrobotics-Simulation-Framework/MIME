"""A wall lying exactly on a lattice line: the flux from the wall numbers against one-sided difference quotients
of the cell areas, for motion to either side.  Box 3 by 1.5, sides on x = 9 and 12 and y = 11."""
import numpy as np
import w2
import at2

chains, m = at2.bodies('box')
P = [w2.Poly(a, b) for a, b in chains[0]]
for c0, tag in (((10.5, 10.25), 'sides on lattice lines'), ((10.5 + 1e-9, 10.25 + 1e-9), '1e-9 off'), ((10.5 + 1e-3, 10.25 + 1e-3), '1e-3 off (control)')):
    g = w2.Geo(P, c0, 0.0, m)
    for U in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        flux = g.flux(U, 0.0)
        out = []
        for h in (1e-4, 1e-6):
            g1 = w2.Geo(P, (c0[0] + h * U[0], c0[1] + h * U[1]), 0.0, m)
            out.append(np.abs((g1.Ax.real - g.Ax.real) / h - flux).max())
        print('SIDE2 %s, motion (%+.0f, %+.0f): worst cell | forward difference quotient of the area - flux | at steps 1e-4, 1e-6: %.2e %.2e ; largest flux %.2f'
              % (tag, U[0], U[1], out[0], out[1], np.abs(flux).max()))
