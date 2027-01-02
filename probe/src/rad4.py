"""rad4.py: RAD (rad.py) for told rigid bodies with the step summed at any number of Gauss places in time (q=2: rad.py itself, to roundoff; q=4: the question of R11TIE). My own derivation.
With y on a's row (1-s) and b's row s: flow part sum_k w_k dt l_i l_j S_k; mass: M0/2 and M1/2 at the ends, +w_k/2 M_k in (a,b), -w_k/2 M_k in (b,a) (the half-and-half form of x'My-xMy', which keeps the books shut for any places).
A part's value at the step's end is its straight-line fit over the step: sum_k w_k (6 s_k - 2) f_k; with two places that is the line through both."""
import numpy as np, scipy.sparse as sp
import rad, step as st
class Rad4(rad.Rad):
    def __init__(s, *a, q=4, **k): super().__init__(*a, **k); x, w = np.polynomial.legendre.leggauss(q); s.gs, s.ws = (x+1)/2, w/2
    def solve(s, dt, new, Q, line, aT, bT, load, hT=None, extra=None):
        if s.matter or extra is not None: st.stop('rad4: told rigid bodies only')
        F, n, M0, M1 = s.F, s.n, s.end['M'], new['M']; aa, ab, ba, bb = M0/2, 0*M0, 0*M0, M1/2; y0, y1 = line; zr = s.rows[s.rig].ravel(); Ks = []; R = np.r_[M0@s.x, np.zeros(n)]+np.r_[load[0], load[1]]
        for g, w, (o, V) in zip(s.gs, s.ws, Q):
            c = y0+g*(y1-y0); c = c.copy(); d = np.zeros(n); d[zr] = V[:3*(F.nb-1)].reshape(-1, 3)[s.rig].ravel()-c[zr]; c = c+d; M_, N = F.mats(o['p'], V, c); Ks.append((o['Ko'], o['Kw'])); s.first = o['v'], V, c, M_, N; A = w*dt*(((N-N.T)/2 if s.skew else N)+o['K']); M = w/2*o['M']; aa = aa+(1-g)**2*A; ab = ab+M+g*(1-g)*A; ba = ba-M+g*(1-g)*A; bb = bb+g*g*A
        A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); d = np.r_[s.t, s.t+n]; fr = np.setdiff1d(np.arange(2*n), d); Y = np.zeros(2*n); Y[s.t] = aT; Y[s.t+n] = bT; D = rad.Lu(A[fr][:, fr].tocsr(), False); Y[fr] = D(R[fr]-A[fr][:, d]@Y[d]); D.free(); r = A@Y-R; s.was = dict(r=(r[:n], r[n:]), K=Ks, f=np.zeros(0), fh=0., Q=Q, load=load); return Y[:n], Y[n:]
    def finish(s, dt, new, a, b, aT, bT):
        w = s.was; ra, rb = w['r']; F = s.F; en = lambda M, v: v@(M@v)/2; push = np.zeros((F.nb-1, 3)); end = push.copy(); z = s.rows[s.rig]; push[s.rig] = (ra+rb)[z]/dt*s.told[s.rig]; end[s.rig] = (4*rb-2*ra)[z]/dt
        if s.endfix and s.law is not None: R = lambda v, x: s.law.at(v[:3*(F.nb-1)])@x[s.rows].ravel(); end += (R(new['v'], b)-sum(h*(6*g-2)*R(o['v'], a+g*(b-a)) for g, h, (o, V) in zip(s.gs, s.ws, w['Q']))).reshape(-1, 3)
        end[s.rig] *= s.told[s.rig]; loss, lossw = (dt*sum(h*(x@(K[j]@x)) for h, x, K in zip(s.ws, (a+g*(b-a) for g in s.gs), w['K'])) for j in (0, 1)); work = ra[s.t]@aT+rb[s.t]@bT+w['load'][0]@a+w['load'][1]@b; e0 = s.end; E0 = en(e0['M'], s.x); E1 = en(new['M'], b)
        o = dict(E=en(new['Mo'], b), stored=0., loss=loss, loss_weak=lossw, work=work, jump=en(e0['M'], a-s.x), E_matter_lost=0.); o['E_weak'] = E1-o['E']; o['own'] = E1-E0+loss+lossw-work; o['false'] = o['E']-en(e0['Mo'], s.x)+loss-work; o['turn'] = loss+abs(work); o['open'] = o['own']+o['jump']; o['shut'] = abs(o['open'])/max(E1, E0, abs(work), 1e-300)
        if not np.isfinite(list(o.values())).all(): st.stop('an energy is not finite')
        s.next = (b, b, None, new, {}); s.nl = a, b, dt; s.end_force = end; return push, o
    def told_step(s, dt, v1, V1):
        v0 = s.end['v']; b = np.asarray(V1, float).ravel(); a = 2*(np.ravel(v1)-v0)/dt-b; new = s.places(v1); Q = [(s.places(v0+dt*(g*a+g*g*(b-a)/2)), a+g*(b-a)) for g in s.gs]; k = s.told[s.rig].ravel(); aT, bT = a[k], b[k]; line = s.last_line(dt); z = np.zeros(s.n)
        for p in range(s.passes): line = s.solve(dt, new, Q, line, aT, bT, (z, z))
        return s.finish(dt, new, *line, aT, bT)
