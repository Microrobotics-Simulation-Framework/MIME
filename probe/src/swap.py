"""swap.py: the frozen build's choices put into this build, one at a time (for the judge's scene). cut3: the room's table is dropped wherever a body's fade is 1 and the room's own fade is nought (its `skip0`), also where three coats overlap. wmX: the weak law's mass part times X. round: its way to a round skin, f / sqrt(1 + f / 2R), f = (r^2 - R^2) / 2R (two half arcs of its rule summed in closed form). even: room cells even to the wall."""
import numpy as np, form as fm, way as wy
def on(names):
    for n in names:
        if n == 'cut3':
            old = fm.Form.weights
            def weights(s, X, own, tags, act, g, nc, inside=0, old=old):
                WT, W = old(s, X, own, tags, act, g, nc, inside); O = [b for b in np.flatnonzero(act) if b > 0]
                if not inside and not act[0] and O: q = np.any([s.one[tags[own, b]] for b in O], axis=0); W[0][:, q] = 0; WT[0][:, q] = 0
                return WT, W
            fm.Form.weights = weights
        elif n[:2] == 'wm':
            old, f = fm.Form.weak, float(n[2:])
            def weak(s, v, old=old, f=f): M, K = old(s, v); return f*M, K
            fm.Form.weak = weak
        elif n == 'round':
            def way(s, x, cs, m): X, Y = wy.linear(m, x[:, 0]-cs[2], 1, 0), wy.linear(m, x[:, 1]-cs[3], 0, 1); f = (wy.mul(X, X)+wy.mul(Y, Y))/(2*s.R); f[0] -= s.R/2; u = f/(2*s.R); u[0] += 1; return wy.mul(f, wy.power(u, -.5))
            def way0(s, x, cs): f = np.maximum(((x[:, 0]-cs[2])**2+(x[:, 1]-cs[3])**2-s.R**2)/(2*s.R), 0); return f/np.sqrt(1+f/(2*s.R))
            fm.Round.way, fm.Round.way0 = way, way0
        elif n == 'even': room = fm.room; fm.room = lambda W, H, s_w, *a: room(W, H, a[1], *a)
        else: raise SystemExit('no swap '+n)
