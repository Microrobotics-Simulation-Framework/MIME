"""three.py: the three-part step with a carrying flow made by one friction step; told bodies.
One step: parts of 7/16, 7/16 (friction at the part's middle, then the flow 2 y - b) and 1/8 (friction at the end). Before each friction the flow is carried from the last friction place to this one.
wind 'made': c(t) = (M + tau K)^-1 M y at t, y the last solved flow, tau = t less the carry's start, bodies' speeds of t put in before the mass acts. 'drawn' (the plant): c(t) = x + (t - t0)/dt (x - older x) from the last two step ends, bodies' speeds of t put in."""
import numpy as np, scipy.sparse as sp, step as st
H3 = (7/16, 7/16, 1/8)
class Three(st.Sim):
    def wind(s, t, v, V, p, y, tau, dt, kind):      # -> the carrying flow at one inner time, and the mass there without the water's own sums
        rig = s.z[:, 0] >= 0; d = s.z[rig, 1:].ravel(); W = V[:3*(s.F.nb-1)].reshape(-1, 3)[rig].ravel(); Mw, Kw = s.F.weak(v); w = Mw+s.I
        if kind == 'drawn': c = s.x+t*(s.x-s.old); c[d] = W; return c, w
        M, K = s.F.mats(p); M = (M+w).tocsr(); K = (K+Kw).tocsr(); u = y.copy(); u[d] = W; A = (M+tau*K).tocsr(); fr = np.setdiff1d(np.arange(s.n), d); D = st.Direct(A[fr][:, fr].tocsr(), True); c = u.copy(); c[fr] = D((M@u-A[:, d]@W)[fr]); D.free(); return c, w
    def bring(s, span, E0, E1, x, y, t0, t1, dt, pose, rate, kind):
        """the carrying from E0 (at t0 of the step) to E1 (at t1), one skew unsymmetric solve. -> carried flow b, leftovers of both row sets, the flow a at the start"""
        n = s.n; M0, M1 = E0['M'], E1['M']; aa, ab, ba, bb = M0/2, 0, 0, M1/2
        for g in st.GT:
            t = t0+g*(t1-t0); v, V = pose(t), rate(t); p = s.F.pieces(v); c, w = s.wind(t, v, V, p, y, g*span, dt, kind); M, N = s.F.mats(p, V, c); s.first = v, V, c, M, N; M = M+w; S = (N-N.T)/2*span
            aa = aa+(1-g)**2/2*S; ab = ab+M/4+g*(1-g)/2*S; ba = ba-M/4+g*(1-g)/2*S; bb = bb+g*g/2*S
        d = np.r_[s.t, s.t+n]; fr = np.setdiff1d(np.arange(2*n), d); A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); R = np.r_[M0@x, np.zeros(n)]; Y = np.zeros(2*n); Y[s.t] = Y[s.t+n] = x[s.t]
        D = st.Direct(A[fr][:, fr].tocsr(), False); Y[fr] = D(R[fr]-A[fr][:, d]@Y[d]); D.free(); r = A@Y-R; return Y[n:], r[:n]+r[n:], Y[:n]
    def three(s, dt, pose, rate, kind='made'):
        """pose(t), rate(t): places and speeds (vectors) at part t of the step. -> force at the step's end, mean force over the step, book"""
        en = lambda M, v: v@(M@v)/2; E = e0 = s.end; x = y = s.x; t0 = tp = 0.; imp = np.zeros(s.n); work = loss = lossw = lost = 0.; parts = []
        for j, h in enumerate(H3):
            mid = j < 2; t1 = tp+h/2 if mid else 1.; k = h*dt/2 if mid else h*dt; n = s.new = s.places(pose(t1)); span = (t1-t0)*dt; b, r1, a = s.bring(span, E, n, x, y, t0, t1, dt, pose, rate, kind); V1 = rate(t1).reshape(-1, 3)[s.told&(s.z[:, 1:] >= 0)]
            lost += en(E['M'], a-x); y, r2, _ = s.core((n['M']+k*n['K']).tocsr(), n['M']@b, V1, np.zeros(0)); m = 2 if mid else 1
            work += r1[s.t]@a[s.t]+m*(r2[s.t]@y[s.t]); loss += m*k*(y@(n['Ko']@y)); lossw += m*k*(y@(n['Kw']@y)); imp += r1+m*r2; f = r1/span+r2/k; parts.append((t1, f[s.z[:, 1:]].ravel().tolist()))
            if not mid: lost += en(n['M'], y-b)
            x = 2*y-b if mid else y; E, t0, tp = n, t1, tp+h; s.p = b
        g = en(n['M'], x)-en(e0['M'], s.x)+lost+loss+lossw-work; o = dict(E=en(n['Mo'], x), loss=loss, loss_weak=lossw, work=work, turn=loss+abs(work), false=en(n['Mo'], x)-en(e0['Mo'], s.x)+loss-work, shut=abs(g)/max(en(n['M'], x), en(e0['M'], s.x), abs(work), 1e-300), parts=parts)
        if not np.isfinite([q for k, q in o.items() if k != 'parts']).all(): st.stop('an energy is not finite')
        s.next = (x, b, None, n, {}); return f[s.z[:, 1:]].reshape(-1, 3), (imp[s.z[:, 1:]]/dt).reshape(-1, 3), o
