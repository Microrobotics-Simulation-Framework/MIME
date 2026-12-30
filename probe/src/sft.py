"""One soft block in water, through either form (march.py), with the strain held in one of three ways. Taken from the older march mov.py; the time rule, the flow's carrying and the forms are unchanged.
python sft.py CASE OUT form=lat|str store=grid|pts|book dt=.05 [T=] [m=1] [fault=1] [Gx=1.1] [sub=1]
store=grid  as before: the places of a few points of the body (polynomials through them); strain = slopes of those polynomials.
store=pts   strain F at the points where the body's stretch energy is SUMMED, laid once in the rest block, carried with the matter; F moves by the slope of the same ride and the same small put-right the places get. Same time rule.
store=book  as pts, and the update of F is the one whose work the solve counted: F_a = F + 2 g1 grad u1 F1*, F_new = F_a + g2 grad u2 F2*. The hand-over of stretch energy is then exact by algebra.
store=mid   as book, but F1*, F2* are the true middles (F_old + F_new)/2 of the two parts of the step, found by passes over the body's part of the matrix only: volume and books both exact, stored energy never under 0.
LEDGER each step: dK + dE + spent - work = handK + handE - lossK - lossE. hand: made or lost by handing the old state over (0 for a right carry, positive = false energy). loss: what the plain (first-order) share of the step always takes, never negative."""
import sys, json, time, math, numpy as np, march as W, soft_scenes as Z, scipy.sparse as sp, scipy.linalg as la, os, multiprocessing as mp
from mov import Grid, Soft, Shift, Flow
TOL, MOST = float(os.environ.get('TOL', 1e-5)), int(os.environ.get('MOST', 20)); MIX = int(os.environ.get('MIX', 0))     # the passes of store=mid: stop, most, how many earlier ones are combined
D_ = 2e-5                                          # half-way, in the rest block, of the four neighbours that give a slope of a ride
def gauss(c, n): g, w = np.polynomial.legendre.leggauss(n); d = np.diff(c); return (c[:-1, None]+d[:, None]*(g+1)/2).ravel(), (d[:, None]*w/2).ravel()
def lay(h, m, fine=0):
    """points of the rest block: 3 Gauss points a piece, pieces .02, .03, .05, .1 at the faces, then at most .16; m times as many. fine=1: from .004 at the faces, doubling: a form with cells of .008 at the corners needs points that see them"""
    o = []
    for L in h:
        e = np.array([0, .004, .012, .028, .06, .12, .22]) if fine else np.cumsum([0, .02, .03, .05, .1]); e = e*min(1., .7*L/e[-1]); k = max(1, math.ceil((2*L-2*e[-1])/.16)); c = np.unique(np.round(np.r_[-L+e, np.linspace(-L+e[-1], L-e[-1], k+1), L-e], 12)); c = np.unique(np.concatenate([c]+[c[:-1]+np.diff(c)*j/m for j in range(1, m)])); o.append(gauss(c, 3))
    (x, a), (y, b) = o; X, Y = np.meshgrid(x, y, indexing='ij'); return np.stack([X.ravel(), Y.ravel()], 1), np.outer(a, b).ravel()
def sat(f, Y, F, block=None):
    """a ride (or a speed field) and its slope by the rest places: the point and its four neighbours go through f together"""
    n = len(Y); P = np.concatenate([Y]+[Y+s*D_*F[:, :, j] for j in (0, 1) for s in (1, -1)]); q = f(P).reshape(5, n, 2); return q[0], np.stack([(q[1]-q[2])/(2*D_), (q[3]-q[4])/(2*D_)], 2)
def one(q):
    f, al, mu, w, more, load = JOB; x, wt, g = f.x[q], f.wt[q], f.tag[q]; r = f.rows(x); D = lambda v: sp.diags(np.sqrt(wt*v)); m, a = mu[g], al[g]; V = sp.vstack([D(2*m)@r[2], D(2*m)@r[5], D(m)@(r[3]+r[4])]).tocsr(); M = sp.vstack([D(a)@r[0], D(a)@r[1]]).tocsr(); v = load(x, g)*wt[:, None]; F = [r[0].T@(wt*a*w[q, 0])+r[1].T@(wt*a*w[q, 1]), r[0].T@v[:, 0]+r[1].T@v[:, 1]]; E, G = 0, 0*F[0]
    z = more(q, x, g, r, wt) if more else None
    if z is not None: A = sp.vstack(z[0]).tocsr(); E = A.T@A; G = -sum(a_.T@b_ for a_, b_ in zip(*z))
    return V.T@V, M.T@M, E, np.stack(F+[G], 1)
def minimum(f, al, mu, w, load, more=None, extra=None, again=None):
    """the march's least energy (march.minimum), with the three parts kept apart for the ledger; extra: (rows, wish) summed at the body's own points"""
    global JOB
    JOB = (f, al, mu, w, more, load); P = np.array_split(np.arange(len(f.x)), max(1, len(f.x)//4000)); V = M = E = 0; F = 0
    with mp.get_context('fork').Pool(W.CORES) as p:
        for a, b, c, d in p.imap_unordered(one, P): V, M, E, F = V+a, M+b, E+c, F+d
    E_, F_, n, far = E, F, 0, []
    while True:
        E, F = E_, F_.copy(); n += 1
        if extra is not None: A = sp.vstack(extra[0]).tocsr(); E = E+A.T@A; F[:, 2] -= sum(a_.T@b_ for a_, b_ in zip(*extra))
        K = (V+M+E).toarray(); lift = float(os.environ.get('LIFT', 1e-13))
        if hasattr(f, 'help'): K[np.diag_indices(f.N)] += f.help; K[f.off] = 0; K[:, f.off] = 0
        dg = np.diag(K).copy(); i = np.flatnonzero(dg > float(os.environ.get('DROP', 1e-26))*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b = d*F.sum(1)[i]; I = np.diag_indices(len(i)); up = lift
        while True:
            Q = A.copy(); Q[I] += up
            try: L = la.cho_factor(Q, lower=True, check_finite=False, overwrite_a=True); break
            except la.LinAlgError: up *= 10
        z = la.cho_solve(L, b)
        for _ in range(6 if lift <= 1e-13 else 0): z += la.cho_solve(L, b-A@z)
        c = np.zeros(f.N); c[i] = d*z
        if again is None: break
        e, new = again(c); far.append(e)
        if e < TOL or n >= MOST: break
        extra = new
    r = dict(n=len(i), up=up/lift, passes=n, far=far, res=float(abs(b-A@z).max()/max(abs(b).max(), 1e-300)), V=float(c@(V@c)), M=float(c@(M@c)), uw=float(F[:, 0]@c), P=float(F[:, 1]@c)); return c, r
def cayley(L, t): A = t/2*L; I = np.eye(2); q = np.linalg.solve(I-A, np.tile(I, (len(L), 1, 1))); return q, q@(I+A)      # middle and end of a turn-and-stretch of unchanged volume
def run(case, out, kw):
    a = dict(dict(dt='.05', e='.25', form='lat', h='1', store='pts', fault='0', nodes='', T='', m='1', Gx='1', sub='1', rho='', ng='4', fine='0'), **kw); o = {k: float(v) for k, v in kw.items() if k not in ('dt', 'e', 'form', 'h', 'store', 'fault', 'nodes', 'T', 'm', 'Gx', 'sub', 'rho', 'ng', 'fine')}
    dt, e, h = float(a['dt']), float(a['e']), float(a['h']); store = a['store']; own = store != 'grid'; book = store in ('book', 'mid'); mid_ = store == 'mid'; sub = int(a['sub']); sc = Z.C[case]; B = sc['bodies'][0]; rho = float(a['rho'] or sc['rho']); room = np.array(Z.ROOM); g1, g2 = (1-e)*dt/2, e*dt; n = int(round(float(a['T'] or sc['T'])/dt)); t0 = time.time(); G = B['G']*float(a['Gx']); rb = B['rb']; hard = np.array([False]); push = sc.get('push')
    S = Soft(B, tuple(map(int, a['nodes'].split(','))) if a['nodes'] else [max(7, int(math.ceil(z/.075))+1) for z in B['h']]); X, w = lay(B['h'], int(a['m']), int(a['fine'])); BX = S.g.base(X); gs = lambda f: S.g.at(S.g.slopes(f).reshape(-1, 4), BX).reshape(-1, 2, 2); gp = lambda f: S.g.at(f, BX); R0 = W.rot(B['th'])
    k_ = [np.linspace(0, 1, max(1, math.ceil(np.hypot(*(q-p))/.2)), endpoint=False)[:, None]*(q-p)+p for p, q in zip(Z.rect(np.array(B['h'])), np.roll(Z.rect(np.array(B['h'])), -1, 0))]; O = np.concatenate(k_); st = sc.get('start') or (lambda X: (X, np.tile(np.eye(2), (len(X), 1, 1)))); put = lambda X: st(X)[0]@R0.T+B['c']; S.x = put(S.g.X); S.start = S.x.copy()
    law = sc.get('law')                            # a body that bends itself: energy G/2 sum a_q F_cq^2, a = inverse square of the rest stretch, told in time (store=book, mid only)
    def act(t):
        if not law: return np.ones((len(X), 2))
        k, c, s_ = Z.wave(law, t); z = 1-2*(c*np.cos(k*X[:, 0])+s_*np.sin(k*X[:, 0]))*X[:, 1]; return np.stack([1/z, z], 1)
    ride = lambda X_, f, tau, g: [X_ := W.ride(X_, f, tau+j*g/sub, g/sub, back=False) for j in range(sub)][-1]
    def back(X_, f, tau, g):
        for j in range(sub): X_ = W.ride(X_, f, tau-j*g/sub, g/sub)
        return X_
    def solve(x, ol, g, w_, t, Yp, Fs, Fq, Fc, share=0.):
        """body at x (grid), outline ol; the energy of Fq + g grad u Fs is summed at the body's own points Yp (or, store=grid, at the form's points, from the polynomials)"""
        al = rho/g; f = W.FORMS[a['form']]([dict(poly=ol, mu=1., th=S.pose(x)[2])], room, al, h, 0., **(dict(ng=int(a['ng'])) if a['form'] == 'lat' else {}), **o); ws = W.pmap(w_, f.x, 1500); more = extra = again = None; use = [Fs]; hist = []
        if own:
            r = f.rows(Yp); ac = np.sqrt(act(t)); s = np.sqrt(w*g*G); slope = lambda c: np.stack([np.stack([r[2]@c, r[3]@c], 1), np.stack([r[4]@c, r[5]@c], 1)], 1); rows = lambda Fs: ([sp.diags(s*ac[:, q]*Fs[:, 0, q])@r[2+2*c]+sp.diags(s*ac[:, q]*Fs[:, 1, q])@r[3+2*c] for c in (0, 1) for q in (0, 1)], [np.sqrt(w*G/g)*ac[:, q]*Fq[:, c, q] for c in (0, 1) for q in (0, 1)]); extra = rows(Fs)
            if mid_:
                def again(c):
                    F_ = cayley(slope(c), share)[0]@Fq; e = float(abs(F_-use[0]).max())
                    if e >= TOL and len(use) < MOST:
                        hist.append((use[0].ravel(), (F_-use[0]).ravel())); del hist[:-MIX-1]
                        if len(hist) > 1: dx, dr = [np.stack([b[i]-a[i] for a, b in zip(hist, hist[1:])], 1) for i in (0, 1)]; ww = np.repeat(np.sqrt(w), 4); y = np.linalg.lstsq(dr*ww[:, None], hist[-1][1]*ww, rcond=1e-8)[0]; F_ = F_-((dx+dr)@y).reshape(F_.shape)      # the last few passes combined (MIX of them; 0: plain)
                        use[:] = [F_]+use                # not on the last pass: the strain is booked with what the last solve used
                    return e, rows(use[0])
        else:
            m = np.flatnonzero(f.tag == 0); Xr = S.rest(x, f.x[m]); Bs = S.g.base(Xr); at_ = lambda v: S.g.at(v.reshape(-1, 4), Bs).reshape(-1, 2, 2); Fsp, Fqp = at_(S.g.slopes(x)), at_(Fc)
            def more(k, x_, tg, r, wt):
                on = tg == 0
                if not on.any(): return None
                j = np.searchsorted(m, k[on]); i = np.flatnonzero(on); P1 = sp.csr_matrix((np.ones(len(j)), (np.arange(len(j)), i)), (len(j), len(k))); A, b = [], []
                for c in (0, 1):
                    for q in (0, 1): s = np.sqrt(wt[on]*g*G); A.append(sp.diags(s*Fsp[j, 0, q])@(P1@r[2+2*c])+sp.diags(s*Fsp[j, 1, q])@(P1@r[3+2*c])); b.append(np.sqrt(wt[on]*G/g)*Fqp[j, c, q])
                return A, b
        def load(x_, tg):
            r = np.zeros((len(x_), 2))
            if push: on = tg == 0; r[on] = push['f0']*Z.g(sc, t)*(np.array(push['a'])+S.rest(x, x_[on])@np.array(push['A']).T)
            return r
        c, inf = minimum(f, np.array([rb*al, al]), np.array([0., 1.]), ws, load, more, extra, again); al_ = np.array([rb*al, al])[f.tag]; inf['ww'] = float((f.wt*al_)@(ws**2).sum(1)); q = np.array([S.pose(x)]); fl = Flow(f, c, q, np.zeros((1, 3)), [ol], hard, room); U = S.pose(x, fl.at(x))[1][None]; fl = Flow(f, c, q, U, [ol], hard, room); r = f.rows(Yp); L = np.stack([np.stack([r[2]@c, r[3]@c], 1), np.stack([r[4]@c, r[5]@c], 1)], 1); inf.update(pts=len(f.x)); L = (L@use[0], cayley(L, share)[1]@Fq if mid_ else None); return fl, U, L, np.stack([r[0]@c, r[1]@c], 1), inf
    sq = lambda F: (F**2).sum((1, 2)); num = lambda v: float(v)
    x0, Y0, F0p, O0 = S.x, put(X), R0@st(X)[1], put(O); q0 = np.array([S.pose(x0)]); F0 = Flow(None, None, q0, np.zeros((1, 3)), [O0], hard, room); U0 = np.zeros((1, 3)); K0 = 0.; E0 = .5*G*(w@(sq(F0p)-2)); res = dict(case=case, args=a, E0=num(E0), rows=[]); Fh, Yh = [F0p.astype('f4')], [Y0.astype('f4')]; W0 = spent = work = 0.; T0 = E0
    if own and not np.allclose(F0p, gs(x0), atol=1e-6): print('start: strain of the grid differs from the given one by', abs(F0p-gs(x0)).max())
    for k in range(1, n+1):
        t = (k-1)*dt; V1 = U0.copy(); mv0 = lambda X_, tau: F0.moved(X_, q0+tau*V1, V1); go1 = lambda v: ride(v, mv0, 0., g1); x1 = go1(x0); w1 = lambda X_: F0.at(back(X_, mv0, g1, g1)); f1 = mv0(x1, g1); xs = S.start if a['fault'] == '1' else x1; Fc = S.g.slopes(xs)-g1*S.g.slopes(f1)
        if own:
            O1 = go1(O0); Y1, Fs1 = sat(go1, Y0, F0p); Fq1 = F0p if book else Fs1-g1*sat(lambda v: mv0(v, g1), Y1, Fs1)[1]
            if a['fault'] == '1': Fq1 = R0@np.tile(np.eye(2), (len(w), 1, 1))
        else: O1 = S.outline(x1); Y1, Fs1 = gp(x1), gs(x1); Fq1 = S.g.at(Fc.reshape(-1, 4), BX).reshape(-1, 2, 2)
        F1, U1, (L1, Fn1), v1, s1 = solve(x1, O1, g1, w1, t+g1, Y1, Fs1, Fq1, Fc, 2*g1); q1 = F1.q; Gt = g1+g2; V2 = 2*U1-U0; mid = lambda X_, tau: 2*F1.moved(X_, q1+tau*V2, V2)-F0.moved(X_, q1+tau*V2, V2); qe = q1+Gt*V2
        if book: xa, Oa, Ya, Fa = x0+2*g1*F1.at(x1), O0+2*g1*F1.at(O1), Y0+2*g1*v1, Fn1 if mid_ else F0p+2*g1*L1; go2 = lambda v: ride(v, mid, g1, g2); x2, O2 = go2(xa), go2(Oa); Y2, Fs2 = sat(go2, Ya, Fa); Fq2 = Fa; f2 = mid(x2, Gt)
        else:
            go2 = lambda v: ride(v, mid, 0., Gt); x2 = go2(x1); f2 = mid(x2, Gt)
            if own: O2 = go2(O1); Y2, Fs2 = sat(go2, Y1, Fs1); fY, gf = sat(lambda v: mid(v, Gt), Y2, Fs2); Fq2 = Fs2-g2*gf
        xs = S.start if a['fault'] == '1' else x2; Fc = S.g.slopes(xs)-g2*S.g.slopes(f2)
        if not own: O2 = S.outline(x2); Y2, Fs2 = gp(x2), gs(x2); Fq2 = S.g.at(Fc.reshape(-1, 4), BX).reshape(-1, 2, 2)
        if own and a['fault'] == '1': Fq2 = R0@np.tile(np.eye(2), (len(w), 1, 1))
        def w2(X_): Y = back(X_, mid, Gt, Gt); return 2*F1.at(Y)-w1(Y)
        F2, U2, (L2, Fn2), v2, s2 = solve(x2, O2, g2, w2, t+dt, Y2, Fs2, Fq2, Fc, g2)
        end = lambda X_: 2*F1.moved(X_, qe, V2)-F0.moved(X_, qe, V2); sh = Shift(lambda X_: g2*(F2.at(X_)-end(X_)), room)
        if book: x3, O3, Y3, F3 = xa+g2*F2.at(x2), Oa+g2*F2.at(O2), Ya+g2*v2, Fn2 if mid_ else Fa+g2*L2
        else:
            x3 = x2+g2*(F2.at(x2)-f2)
            if own: O3 = O2+g2*(F2.at(O2)-end(O2)); Y3, F3 = Y2+g2*(v2-fY), Fs2+g2*(L2-gf)
            else: O3 = S.outline(x3); Y3, F3 = gp(x3), gs(x3)
        # the ledger
        a0_, a1_, a2_ = [act(v)[:, None] for v in (t, t+g1, t+dt)]; E3 = .5*G*(w@(sq(F3*np.sqrt(a2_))-2)); q1_, q2_ = g1/2, g2/2; Kw1, K1, K2, Kw2 = q1_*s1['ww'], q1_*s1['M'], q2_*s2['M'], q2_*s2['ww']; Km = 4*K1-2*g1*s1['uw']+Kw1; lossK = K2-g2*s2['uw']+Kw2; handK1, handK2 = Kw1-K0, Kw2-Km
        P1, P2 = G*a1_*((Fq1+g1*L1)*L1), G*a2_*((Fq2+g2*L2)*L2); dl = (.5*G*g2**2*a2_*L2**2).sum((1, 2)); Fm_ = Fa if law else F0p; wa = .5*G*float(w@((a1_-a0_)*F0p**2+(a2_-a1_)*Fm_**2).sum((1, 2))); comp = .5*G*(a2_*F3**2-a0_*F0p**2)-2*g1*P1-g2*P2+.5*G*g2**2*a2_*L2**2-.5*G*((a1_-a0_)*F0p**2+(a2_-a1_)*Fm_**2); loc = w*comp.sum((1, 2)); j = int(abs(loc/w).argmax()); sp_, wk = 2*g1*s1['V']+g2*s2['V'], 2*g1*s1['P']+g2*s2['P']+wa; spent += sp_; work += wk; det = np.linalg.det(F3); i0, i1 = int(det.argmin()), int(det.argmax()); I3 = sq(F3*np.sqrt(a2_))-2; jm = int(I3.argmax()); Elog = -G*(w@np.log(np.clip(det, 1e-300, None)))
        led = dict(K=num(K2), Ew=num(E3), spent=num(spent), work=num(work), step=num(K2+E3-K0-E0+sp_-wk), handK=num(handK1+handK2), handE=num(loc.sum()), handEabs=num(abs(loc).sum()), lossK=num(lossK), lossE=num(w@dl), total=num(K2+E3+spent-work-T0), comp=(w@comp.reshape(-1, 4)).tolist(), where=X[j].round(3).tolist(), what=comp[j].round(6).ravel().tolist(), helper=num(K2+E3-K0-E0+sp_-wk-(handK1+handK2+loc.sum()-lossK-w@dl)))
        q3 = np.array([S.pose(x3)]); pb = S.g.base(Z.PROBE*S.g.h); m_ = (w@F3.reshape(-1, 4)/w.sum()).tolist(); row = dict(t=t+dt, F=[], E=num(E3+Elog), led=led, shift=sh.most, spot=sh.spot, s1=s1, s2=s2, b={0: dict(c=q3[0, :2].tolist(), v=U2[0, :2].tolist(), F=m_, P=(S.g.at(x3, pb)-S.g.at(S.start, pb)).tolist(), det=[num(det[i0]), num(det[i1])], dat=[X[i0].round(3).tolist(), X[i1].round(3).tolist()], area=num(w@det/w.sum()), detrms=num(np.sqrt(w@(det-1)**2/w.sum())), Imax=[num(I3[jm]), *X[jm].round(3).tolist()], off=num(abs(Y3-gp(x3)).max()))})
        F0 = Flow(F2.f, F2.c, q3, U2, [O3], hard, room); F0.pre = sh; F0.k = F2.k; q0, x0, U0, Y0, F0p, O0, K0, E0 = q3, x3, U2, Y3, F3, O3, K2, E3; res['rows'].append(row); Fh.append(F3.astype('f4')); Yh.append(Y3.astype('f4')); b_ = row['b'][0]
        print('%.4f c %.5f %.5f v %.5f %.5f E %.5g (|F| %.5g) K %.5g | step %+.2e handK %+.2e handE %+.2e (abs %.1e) lossK %.1e lossE %.1e rest %+.1e | total %+.3g | det %.3f %.3f at %s area %.4f Imax %.3g off %.1e shift %.1e n %d pts %d up %g passes %d %d %ds' % (t+dt, *b_['c'], *b_['v'], row['E'], E3, K2, led['step'], led['handK'], led['handE'], led['handEabs'], led['lossK'], led['lossE'], led['helper'], led['total'], *b_['det'], b_['dat'][0], b_['area'], b_['Imax'][0], b_['off'], sh.most, s2['n'], s2['pts'], s2['up'], s1['passes'], s2['passes'], time.time()-t0), flush=True); json.dump(res, open(out, 'w')); np.savez_compressed(out.replace('.json', '.npz'), X=X, w=w, F=np.array(Fh), Y=np.array(Yh))
        if not np.isfinite(row['E']+K2) or abs(E3) > 1e4 or det.min() < -5: print('broken'); break
if __name__ == '__main__': run(sys.argv[1], sys.argv[2], dict(z.split('=') for z in sys.argv[3:]))
