"""newsoft.py SCENES.json NAME STEP tag=NAME [level= ahead=1 wind=rub ...]: the same three-part step for one soft block (matter that stores energy), on the frozen soft.py.
Part: carry to the grid bent as the matter lies where friction is read, then one symmetric solve of friction and stored energy together: matter half way in the first two parts, at the end in the last."""
import sys, os, json, time, resource, numpy as np, step as st, form as fo, soft as so, new
ex = new.ex
class Soft3(so.Soft):
    def __init__(s, *a, ahead=2, parts=new.PARTS, **k): super().__init__(*a, **{q: v for q, v in k.items() if q in ('log', 'points')}); z = np.zeros(s.F.n); s.ahead, s.parts = ahead, parts; s.S = dict(t=0., X=s.m.X.copy(), tm=0., P=s.P.copy(), x=z, y=z, a=z, M=s.M0, vX=np.zeros_like(s.m.X)); s.m0 = s.M0; s.turns = []
    def part(s, S, h, z, Xm):
        """Xm: trial places of the matter where friction is read"""
        F, m = s.F, s.m; z1 = z*h; t0 = S['t']; tm = t0+z1; hc = tm-S['tm']; last = z == 1.; s.P = S['P']; Pm = s.coat(Xm); dP = (Pm-S['P'])/hc; geo = []; N2 = []
        for g in st.q2:
            G, _, M, K, _ = mats(s, S['P']+g*hc*dP, dP, 3); c = S['y']+(g*hc)*S['a']*(s.ahead > 0); f = st.factor((M+g*hc*K).tocsr(), True); c = np.ravel(f(M@c)); f.free(); N = F.sums(*G, 4, c)[2]; geo.append(M); N2.append((N-N.T)/2)
        g1, M1o, M1, K1, K1o = mats(s, Pm, None, 3); x0 = S['x']; a, b = so.carry(F, geo, N2, S['M'], M1, hc, x0); bk1 = ex(M1, b)-ex(S['M'], x0)+ex(S['M'], a-x0)
        c = g1[0]; i = slice(F.off[1]+F.nc[1], F.off[2]); V = m.speeds(c['V'][i], c['C'][i], F.Col[i], F.n); C = (V.T@m.C0@V).tocsr(); L, mid = s.rows(c, Xm); X0 = S['X'].ravel(); r = lambda t: np.array([0. if q is None else q[0]*so.ramp(t) for q in s.told]); told = [k for k in range(3) if s.told[k] is not None]; gm = np.array([0. if q is None else q for q in s.given]); fm = s.push(tm, m, Xm) if s.push else np.zeros(2*m.N); ld = L.T@(gm*so.ramp(tm))+V.T@fm; f2 = fm.reshape(-1, 2); Yc = Xm-mid; given = gm*so.ramp(tm)+np.array([*f2.sum(0), (Yc[:, 0]*f2[:, 1]-Yc[:, 1]*f2[:, 0]).sum()])
        v = r(t0+h) if last else (r(t0)+r(t0+h))/2; f = st.factor((M1/z1+K1+z1*C).tocsr(), True); y = np.ravel(f(M1@b/z1+ld-V.T@(m.C0@X0))); q = np.zeros(3)
        if told: Lt = L[told].toarray(); Y = f(Lt.T).reshape(F.n, -1); q[told] = np.linalg.solve(Lt@Y, v[told]-Lt@y); y = y+Y@q[told]
        left = b-x0
        if s.ahead == 2:                                                         # what the solve leaves of the carry's change, told mean speeds held at nought
            left = np.ravel(f(M1@(b-x0)/z1))
            if told: left = left-Y@np.linalg.solve(Lt@Y, Lt@left)
        f.free(); d = V@y; Xs = (X0+z1*d).reshape(-1, 2); Xe = (X0+h*d).reshape(-1, 2); w = y if last else 2*y-b; lo = h*float(y@(K1@y)); W = h*float(y@(L.T@q+ld)); bk2 = ex(M1, w)-ex(M1, b)+m.energy(Xe)-m.energy(X0)+lo-W+(ex(M1, y-b)+m.energy(Xe-X0.reshape(-1, 2)) if last else 0.)
        N = dict(t=t0+h, X=Xe, tm=tm, P=Pm, x=w, y=y, a=left/hc, M=M1, vX=d.reshape(-1, 2)); return N, dict(Xs=Xs, push=h*q, drive=h*(q+given), end=q, weak=ex(M1, w)-ex(M1o, w), weak_loss=h*float(y@((K1-K1o)@y)), work=W, loss=lo, book=max(abs(bk1), abs(bk2)), mid=mid, mean=L@y, g1=g1, Eo=ex(M1o, w), det=m.det(Xe), Ko=K1o)
    def settle(s, S, h, z, most=40):
        tol = 1e-8*.03*s.F.H/.25; X = S['X']+z*h*S['vX']; xs, rs = [], []
        for k in range(1, most+1):
            N, o = s.part(S, h, z, X); r = o['Xs']-X; xs.append(X.ravel()); rs.append(r.ravel())
            if abs(r).max() < tol: return N, o, k
            xs, rs = xs[-6:], rs[-6:]; X = o['Xs']
            if len(rs) > 1: dR = np.stack([rs[-1]-q for q in rs[:-1]], 1); dX = np.stack([xs[-1]-q for q in xs[:-1]], 1); q = np.linalg.lstsq(dR, rs[-1], rcond=1e-10)[0]; X = (xs[-1]+rs[-1]-(dX+dR)@q).reshape(-1, 2)
        raise st.NotSettled('bent grid moves %.1e after %d repeats' % (abs(r).max(), most))
    def advance(s, dt, deep=0):
        w0 = time.time(); S = s.S; out = []; n = 0
        try:
            for share, z in s.parts: S, o, k = s.settle(S, share*dt, z); n += k; out.append(o)
        except st.NotSettled as e:
            if deep == 4: raise st.Stop('after four halvings: '+str(e))
            s.log('HALVED at t %.4f: %s' % (s.S['t'], e)); s.advance(dt/2, deep+1); return s.advance(dt/2, deep+1)
        if min(o['det'][0] for o in out) <= 0: raise st.Stop('matter folded')
        e0 = ex(s.S['M'], s.S['x'])+s.m.energy(s.S['X']); S['t'] = S['tm'] = s.S['t']+dt; E = ex(S['M'], S['x']); sE = s.m.energy(S['X']); W = sum(o['work'] for o in out); rise = E+sE-e0-W
        if not np.isfinite([E, sE, W]).all(): raise st.Stop('energy not finite')
        lo = sum(o['loss'] for o in out); turn = max(abs(W), lo); s.turns.append(turn); up = rise+lo
        if up > 1e-6*min(turn, np.mean(s.turns)): s.log('RISE t %.4f: energy + loss - work = %.2e, %.1e of this step\'s turnover; the books are open by %.1e; energy alone less work: %.2e' % (S['t'], up, up/max(turn, 1e-300), max(o['book'] for o in out), rise))
        s.S = S; s.t = S['t']; s.P = S['P']; s.m.X = S['X']; l = out[-1]; h = dict(t=S['t'], step=dt, force=l['end'], push=sum(o['push'] for o in out)/dt, drive=sum(o['drive'] for o in out)/dt, weak=l['weak'], weak_loss=sum(o['weak_loss'] for o in out), mean=l['mean'], mid=l['mid'], energy=l['Eo'], stored=sE, rise=rise, work=W, loss=sum(o['loss']-o['weak_loss'] for o in out), book=max(o['book'] for o in out), book1=out[0]['book'], book2=l['book'], det=l['det'], repeats=n, alarm=0., parts=[o['end'].tolist() for o in out], corners=S['P'][s.F.kn[1]].tolist(), wall=time.time()-w0); s.hist.append(h); return h
Soft = Soft3; Matter = so.Matter
def mats(s, P, dP, want):
    """as the frozen mats: ((places, pieces), M without the weak law, M, K, K without)"""
    F = s.F; c = F.place(np.array([[*P[s.skin].mean(0), 0]]), None, {1: (P, np.zeros_like(P) if dP is None else dP)}); pc = F.pieces(c); e = pc[1].sum()-F.area
    if abs(e) > 1e-9*F.area: raise st.Stop('area of the weights off by %.1e' % e)
    M, K, _ = F.sums(c, pc, want); Mw, Kw = F.weakm(c); return (c, pc), M, M+F.eps*Mw, None if K is None else K+F.eps*Kw, K
def main(a):
    """the frozen soft.main with this step in place of its own"""
    o = dict(z.split('=', 1) for z in a[3:]); tag = o.pop('tag'); ah = int(o.pop('ahead', 2)); so.Soft = lambda *b, **k: Soft3(*b, ahead=ah, **k); os.makedirs('out', exist_ok=True); so.main([*a[:3], 'out/%s.json' % tag]+['%s=%s' % z for z in o.items()]); print(tag, 'GB %.2f' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
