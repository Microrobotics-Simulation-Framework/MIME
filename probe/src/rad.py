"""rad.py: the step of RECIPE.md (friction inside the carrying stage) on build 1's form. Everything of the form comes from build 1's files, unchanged; only the step is here.
Flow in the step: x(s) = a + s (b - a). One unsymmetric solve of twice the amounts a pass. Section numbers are RECIPE.md's."""
import numpy as np, scipy.sparse as sp
import step as st, matter as mt, film as fl
GT = st.GT; R3 = np.sqrt(3.)
class Lu(st.Direct):
    """the unsymmetric solve, refined until under 1e-12 of the load (scaled by the diagonal)"""
    worst = 0.
    def __call__(s, b):
        D = s.d if b.ndim == 1 else s.d[:, None]; g = D*b; nb = np.linalg.norm(g, axis=0); nb = np.where(nb > 0, nb, 1.); x = s.raw(g); r = (g-s.full@x).astype(float); e = (np.linalg.norm(r, axis=0)/nb).max()
        for _ in range(8):
            if e <= 1e-12: break
            y = x+s.raw(r); r1 = (g-s.full@y).astype(float); e1 = (np.linalg.norm(r1, axis=0)/nb).max()
            if not e1 < e: break
            x, r, e = y, r1, e1
        if not np.isfinite(x).all(): st.stop('a solve is not finite')
        Lu.worst = max(Lu.worst, e)
        if e > 1e-9: print('LEFTOVER %.1e of the load in the unsymmetric solve' % e, flush=True)
        return D*x
class Rad(st.Sim):
    law = None                                      # the films of the scene (film.Films); endfix: read the closing film's end part
    endfix, wrong, tie = True, False, False
    def __init__(s, *a, **k): super().__init__(*a, **k); s.la = s.lb = None; s.ldt = 1.; s.rows = s.z[:, 1:]; s.rig = s.z[:, 0] >= 0
    def places(s, v): o = super().places(v); o['mid'] = {i: s.mid[i] for i in s.matter}; return o
    def last_line(s, dt): return (np.zeros(s.n),)*2 if s.lb is None else (s.lb, s.lb+(s.lb-s.la)*(dt/s.ldt))
    def solve(s, dt, new, Q, line, aT, bT, load, hT=None, extra=None):
        """section 1 (and 6): Q = [(places at s_q, speeds of the places)]; line: the carrying flow's amounts at s = 0 and 1; aT, bT: told speeds; load: (to a's rows, to b's); hT: told means of matter at s_1, s_2; extra: friction added to the bodies' rows at s_1, s_2"""
        F, n, M0, M1 = s.F, s.n, s.end['M'], new['M']; aa, ab, ba, bb = M0/2, 0*M0, 0*M0, M1/2; y0, y1 = line; zr = s.rows[s.rig].ravel(); Ks = []; X0 = {i: X.T.ravel() for i, X in s.X.items()}; R = np.r_[M0@s.x, np.zeros(n)]+np.r_[load[0], load[1]]; H = []; h = []
        for k, (g, (o, V)) in enumerate(zip(GT, Q)):
            c = y0+g*(y1-y0); d = np.zeros(n); d[zr] = V[:3*(F.nb-1)].reshape(-1, 3)[s.rig].ravel()-c[zr]; K, Ko = o['K'], o['Ko']
            if s.wrong: K, Ko = new['K'], new['Ko']
            if s.tie: z = s.z[s.rig, 0]; C = K[:, z].toarray(); d[z] = -np.linalg.solve(C[z], C.T@d)
            c = c+d; M_, N = F.mats(o['p'], V, c); s.first = o['v'], V, c, M_, N; S = (N-N.T)/2 if s.skew else N
            if extra is not None: I, J = np.meshgrid(zr, zr, indexing='ij'); E = sp.csr_matrix((extra[k].ravel(), (I.ravel(), J.ravel())), shape=(n, n)); K, Ko = (K+E).tocsr(), (Ko+E).tocsr()
            Ks.append((Ko, o['Kw'])); S = dt*(S+K); M = o['M']; l = 1-g, g; aa = aa+l[0]*l[0]/2*S; ab = ab+M/4+l[0]*g/2*S; ba = ba-M/4+l[0]*g/2*S; bb = bb+g*g/2*S
            for i in s.matter:
                B = o['V'][i].T@s.C0[i]
                for k2, g2 in enumerate(GT):
                    P = (dt*dt/2*(.5-(1-g)*g2))*(B@Q[k2][0]['V'][i]); m = 1-g2, g2; aa = aa+l[0]*m[0]*P; ab = ab+l[0]*m[1]*P; ba = ba+l[1]*m[0]*P; bb = bb+l[1]*m[1]*P
                f = dt/2*(B@X0[i]); R -= np.r_[l[0]*f, l[1]*f]
            if o['H'].shape[1]: H.append(dt/2*np.r_[l[0]*o['H'], l[1]*o['H']]); h.append(dt/2*hT[k])
        A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); d = np.r_[s.t, s.t+n]; fr = np.setdiff1d(np.arange(2*n), d); Y = np.zeros(2*n); Y[s.t] = aT; Y[s.t+n] = bT; D = Lu(A[fr][:, fr].tocsr(), False); Y[fr] = D(R[fr]-A[fr][:, d]@Y[d]); f = np.zeros(0)
        if H: H = np.concatenate(H, 1); h = np.concatenate(h); Z = np.zeros_like(H); Z[fr] = D(H[fr]); f = np.linalg.solve(H.T@Z, h-H.T@Y); Y += Z@f
        D.free(); r = A@Y-R-(H@f if len(f) else 0.); s.was = dict(r=(r[:n], r[n:]), K=Ks, f=f, fh=float(f@h) if len(f) else 0., Q=Q, load=load); return Y[:n], Y[n:]
    def finish(s, dt, new, a, b, aT, bT):
        """section 4: forces, and the books"""
        w = s.was; ra, rb = w['r']; F = s.F; en = lambda M, v: v@(M@v)/2; push = np.zeros((F.nb-1, 3)); end = push.copy(); z = s.rows[s.rig]; push[s.rig] = (ra+rb)[z]/dt*s.told[s.rig]; end[s.rig] = (4*rb-2*ra)[z]/dt
        if s.endfix and s.law is not None: l = (1-GT[0])/(GT[1]-GT[0]); R = lambda v, x: s.law.at(v[:3*(F.nb-1)])@x[s.rows].ravel(); q = [R(o['v'], a+g*(b-a)) for g, (o, V) in zip(GT, w['Q'])]; end += (R(new['v'], b)-l*q[1]-(1-l)*q[0]).reshape(-1, 3)
        end[s.rig] *= s.told[s.rig]; W0 = sum(m.energy(s.X[i]) for i, m in s.matter.items()); X = {}; Wa = 0.; drive = np.zeros(3)
        for i, m in s.matter.items():
            u = [(o['V'][i]@(a+g*(b-a))).reshape(2, -1).T for g, (o, V) in zip(GT, w['Q'])]; X[i] = s.X[i]+dt/2*(u[0]+u[1]); Wa += m.energy(dt*((.5-GT[0])*u[0]+(.5-GT[1])*u[1])); s.slope = R3*(u[1]-u[0]); k = s.told[i-1]
            if k.any(): push[i-1, k] = w['f'].reshape(2, -1).mean(0); end[i-1] = push[i-1]
        loss, lossw = (dt/2*sum(x@(K[j]@x) for x, K in zip((a+g*(b-a) for g in GT), w['K'])) for j in (0, 1)); W1 = sum(m.energy(X[i]) for i, m in s.matter.items()); work = ra[s.t]@aT+rb[s.t]@bT+w['load'][0]@a+w['load'][1]@b+w['fh']; e0 = s.end; E0 = en(e0['M'], s.x)+W0; E1 = en(new['M'], b)+W1
        o = dict(E=en(new['Mo'], b)+W1, stored=W1, loss=loss, loss_weak=lossw, work=work, jump=en(e0['M'], a-s.x), E_matter_lost=Wa); o['E_weak'] = E1-o['E']; o['own'] = E1-E0+loss+lossw-work; o['false'] = o['E']-en(e0['Mo'], s.x)-W0+loss-work; o['turn'] = loss+abs(work); o['shut'] = abs(o['own']+o['jump']+Wa)/max(E1, E0, abs(work), 1e-300); o['open'] = o['own']+o['jump']+Wa
        if not np.isfinite(list(o.values())).all(): st.stop('an energy is not finite')
        for i, m in s.matter.items():
            o['det'] = m.det(X[i])
            if not o['det'][0] > 0: st.stop('matter folded: det F %.3g' % o['det'][0])
        s.next = (b, b, None, new, X); s.nl = a, b, dt; s.end_force = end; return push, o
    def accept(s): super().accept(); s.la, s.lb, s.ldt = s.nl
    def told_step(s, dt, v1, V1):
        """section 2 and 3: bodies whose places and end speeds are told"""
        v0 = s.end['v']; b = np.asarray(V1, float).ravel(); a = 2*(np.ravel(v1)-v0)/dt-b; new = s.places(v1); Q = [(s.places(v0+dt*(g*a+g*g*(b-a)/2)), a+g*(b-a)) for g in GT]; k = s.told[s.rig].ravel(); aT, bT = a[k], b[k]; line = s.last_line(dt); z = np.zeros(s.n)
        for p in range(s.passes): line = s.solve(dt, new, Q, line, aT, bT, (z, z))
        return s.finish(dt, new, *line, aT, bT)
    # ---- matter (section 6)
    def core(s, i, X): m = s.matter[i]; x = np.zeros_like(m.G.X); k = m.ncore; x[m.G.T[m.big][:, [1, 2, 0]].ravel()[:k]] = X[m.el[:k, 1]]; return x
    def settle(s, dt, load, hT, tol=1e-8, most=25):
        """load: (Q) -> loads of a's and b's rows; hT: told means at s_1, s_2"""
        F = s.F; v0 = s.end['v']; k0 = 3*(F.nb-1); v = v0+dt*getattr(s, 'dv', np.zeros_like(v0)); small = min(np.hypot(*(b.G.X[b.G.E[:, 1]]-b.G.X[b.G.E[:, 0]]).T).min() for b in F.b if b.shear is not None); ds, L, Z = [], [], []; line = s.last_line(dt); bump = {}; none = np.zeros(0); flow = np.inf
        for it in range(most):
            half = (v0+v)/2
            if bump: q0, x0 = F.split(v0); x1 = F.split(v)[1]; half = F.join(np.zeros((F.nb-1, 3)), {i: mt.coat(s.matter[i].G, (x0[i]+x1[i])/2+bump[i]) for i in s.matter})
            c = half-(v0+v)/2; new = s.places(v); Q = [(s.places(v0+g*(v-v0)+4*g*(1-g)*c), (v-v0)/dt+4*(1-2*g)*c/dt) for g in GT]; a, b = s.solve(dt, new, Q, line, none, none, load(Q), hT); e0 = s.end['M']; d = lambda p, q: p@(e0@p)+q@(new['M']@q); flow = np.sqrt(d(a-line[0], b-line[1])/max(d(a, b), 1e-300)); line = a, b; f, o = s.finish(dt, new, a, b, none, none); bump = {i: s.core(i, -dt/8*s.slope) for i in s.matter}
            w = v.copy(); w[k0:] = np.concatenate([s.grid(i, s.next[4][i]).ravel() for i in s.matter]); e = abs(w-v).max(); ds.append('%.1e/%.0e' % (e, flow))
            if e < tol*small and flow < 1e-6: s.dv = (v-v0)/dt; o['repeats'] = it+1; return f, o
            L.append((w-v)[k0:]); Z.append(w[k0:].copy()); L, Z = L[-4:], Z[-4:]
            if len(L) > 1: D = np.diff(np.stack(L, 1), axis=1); q = np.linalg.norm(D, axis=0); w[k0:] -= np.diff(np.stack(Z, 1), axis=1)@(np.linalg.lstsq(D/q, L[-1], rcond=1e-6)[0]/q)
            v = w
        raise st.Unsettled('the soft corners did not settle: %s against %.1e' % (' '.join(ds), tol*small))
