"""largest error in the light and heavy parts at big density jumps; W and P."""
import numpy as np
from att1d import *
sm = (lambda X: .3 + .1 * np.sin(TAU * X), lambda X: .1 * TAU * np.cos(TAU * X))
for R in (2., 1e3, 1e6):
    for N in (64, 128):
        fl = Flight(*sm, rho_jump(R), n=16 * N); lat = lat_uniform(N); nst = 2 * N; dt = .8 / nst
        uw = run_w(lat, fl, dt, nst)['u']; up = lat.nodal(fl.u0)
        for k in range(nst): up = pointfit(lat, fl.w, fl.x((k + 1) * dt), lat.read(up, fl.x(k * dt)))
        heavy = (fl.X > .25) & (fl.X < .75)
        ew = np.abs(lat.read(uw, fl.x(.8)) - fl.c); ep = np.abs(lat.read(up, fl.x(.8)) - fl.c)
        print(f"R {R:g} N {N}: W largest error light {ew[~heavy].max():.3e} heavy {ew[heavy].max():.3e} | P light {ep[~heavy].max():.3e} heavy {ep[heavy].max():.3e}", flush=True)
