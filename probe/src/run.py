"""scenes at rest, events at rest, and motion.  python run.py rest K0 K1 | ev KIND K0 K1 | mo CASE rho=.. n=.. form=.."""
import sys, json, time
from one import *
FO = dict(all=ALL, xsplit=dict(ALL, split=0, tie=0), xtie=dict(ALL, tie=0), xtouch=dict(ALL, touch=0), xlift=dict(ALL, lift='share'), xl=dict(ALL, l='W'), xown=dict(ALL, own=0, tie=0), xfade=dict(ALL, fade=0), xtrans=dict(ALL, trans='R0'),
          osplit=dict(PRES, split=1, touch=1, lift='own'), ol=dict(PRES, l='H', lift='own'), oown=dict(PRES, own=1), pres=PRES)
SEED = 4177
def lev(x): return 1.15*2.**-max(np.ceil(np.log2(1/x)), 0)
cont = lambda: box((.03, .02), 7.3, 7.1, 0, True)
def scene(k):
    """kind, bodies, sources"""
    r = np.random.default_rng([SEED, k]); kind = ('ordinary', 'thin', 'sealed', 'spin', 'pair', 'film')[k % 6]; c = r.uniform(-.8, .8, 2); th = r.uniform(0, np.pi)
    if kind == 'ordinary': b = [Disc(c, r.uniform(.5, 1.1))] if k//6 % 2 else [box(c, r.uniform(1, 2.2), r.uniform(.8, 1.4), th)]; s = [Src(lev(.6), b[0])]
    if kind == 'thin': b = [box(c, r.uniform(1.6, 2.6), 10**r.uniform(-3, -1), th)]; s = [Src(lev(.3), b[0])]
    if kind == 'sealed':
        w = box((r.uniform(-.5, .5), r.uniform(-.5, .5)), 14, 10**r.uniform(-3, -.6), th); n = w.N[0]*(1 if r.random() < .5 else -1); a = r.uniform(.3, .7)
        d = Disc(w.c+n*(a+w.t/2+r.uniform(.3, .8))+w.T[0]*r.uniform(-1, 1)*.5, a) if 1 else 0; b = [w, d]; s = [Src(lev(.5), w), Src(lev(a/1.6), d)]
    if kind == 'spin': b = [Disc(c, 10**r.uniform(-2.3, -1))]; s = [Src(lev(b[0].a/1.6), b[0])]
    if kind == 'pair': a, a2 = r.uniform(.3, .8, 2); g = 10**r.uniform(-1.3, 0); u = np.array([np.cos(2*th), np.sin(2*th)]); b = [Disc(c-u*(a+g/2), a), Disc(c+u*(a2+g/2), a2)]; s = [Src(lev(q.a/1.6), q) for q in b]+[Src(lev(min(1, np.sqrt(a*g)/2)), p=c)]
    if kind == 'film':
        g = 10**r.uniform(-3, -1.3); u = np.array([np.cos(th), np.sin(th)])
        if k//6 % 2: a, a2 = r.uniform(.3, .8, 2); b = [Disc(c-u*(a+g/2), a), Disc(c+u*(a2+g/2), a2)]; s = [Src(lev(q.a/1.6), q) for q in b]+[Src(lev(np.sqrt(2*a*a2/(a+a2)*g)/2), p=c)]
        else:
            t = r.uniform(.4, .8, 2); L = r.uniform(.8, 1.6); v = np.array([-u[1], u[0]]); b = [box(c+v*(g+t[0])/2, L, t[0], th), box(c-v*(g+t[1])/2, L, t[1], th)]
            s = [Src(lev(.3), q) for q in b]+[Src(lev(3*g), p=c+e*u*L/2) for e in (-1, 1)]
    return kind, b, s
O = np.array([-4.5, -4.5])
def frame(k, m=1):
    r = np.random.default_rng([SEED, k, 7]); return O+r.uniform(-.4, .4, 2)
def solve(b, s, cfg, o, h=1., f=1., ng=5):
    sp_ = Space([Src(q.s*f, q.b, q.p) for q in s], [cont()]+b, cfg, o, int(round(9/h)), h=h, ng=ng).matrices(); return sp_.resist(), sp_
def out(**k): print(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()}), flush=True)
def rest(k):
    kind, b, s = scene(k); o = frame(k); f = (.25, .25) if kind != 'film' else (.5, .5); R = solve(b, s, dict(ALL, fade=0), o, *f)[0]; R2 = solve(b, s, dict(ALL, fade=0, own=0, tie=0), o, *f)[0]
    idx = slice(None) if kind != 'sealed' else slice(3, 6); d = np.sqrt(np.diag(R)); er = lambda A: float(np.max(np.abs((A-R)/np.outer(d, d))[idx, idx]))
    rec = dict(k=k, kind=kind, t=b[0].t, ref=er(R2), diag=np.diag(R))
    for nm, cfg in FO.items():
        if nm == 'xtrans': continue
        try:
            A, S = solve(b, s, cfg, o); rec[nm] = er(A)
            if kind == 'sealed':                       # flow that crosses the wall when the disc moves: net volume asked of the room, per disc speed x size
                w = b[0]; C = S.X-w.c; sd = C@w.N[0] > 0; div = (S.G[0]+S.G[3])@S.u[:, 3:5]; rec['leak_'+nm] = float(np.abs(S.W[sd]@div[sd]).max()/(2*b[1].a))
            if nm in ('all', 'pres'): rec['n_'+nm] = S.N; rec['forced'] = S.forced
        except Exception as e: rec[nm] = None; rec['bad_'+nm] = str(e)[:80]
    out(**rec)
def events(kind, k):
    """a body on a straight path; the first change of the list of pieces after a random start; force just before and just past"""
    r = np.random.default_rng([SEED, 1000+k]); th = r.uniform(0, np.pi) if k % 4 else 0.; u = np.array([np.cos(v := r.uniform(0, 6.28)), np.sin(v)]); c = r.uniform(-.5, .5, 2)
    if kind == 'disc': a = r.uniform(.25, 1.); mk = lambda z: [Disc(c+z*u, a)]
    if kind == 'box': L = r.uniform(.5, 2, 2); mk = lambda z: [box(c+z*u, *L, th)]
    if kind == 'plate': L = r.uniform(1.6, 2.6), 10**r.uniform(-2.5, -.7); mk = lambda z: [box(c+z*u, *L, th)]
    src = lambda b: [Src(1.15, b[0])]; o = frame(k)
    def sig(z): b = mk(z); s = Space(src(b), [cont()]+b, dict(ALL, own=0, tie=0, fade=0), o, 9, ng=3); return s.has.tobytes()+s.cnt.tobytes()+str(sorted((m, len(v)) for m, v in s.node.items())).encode()
    a = 0.; A = sig(a); b = a
    while sig(b) == A: a = b; b += .02
    for _ in range(36):
        m = .5*(a+b)
        if sig(m) == A: a = m
        else: b = m
    z0 = .5*(a+b); rec = dict(kind=kind, k=k, z=z0)
    for nm in ('all', 'xtie', 'xsplit', 'xown', 'pres'):
        r_ = [np.diag(solve(mk(z0+e), src(mk(z0+e)), FO[nm], o)[0]) for e in (-3e-7, -1e-7, 1e-7, 3e-7)]; rec[nm] = [np.max(np.abs(r_[2]-r_[1])/r_[1]), np.max(np.abs([r_[1]-r_[0], r_[3]-r_[2]])/r_[1])]
    out(**rec)
CASES = dict(box=lambda p, th: (box(p, 1.5, .9, .4+th), .6), disc=lambda p, th: (Disc(p, .7), .6), plate=lambda p, th: (box(p, 1.9, .06, .9+th), .3), wall=lambda p, th: (box(p, 2.6, .05, .35+th), .5),
             spinner=lambda p, th: (Disc(p, .12), .12/1.6), side=lambda p, th: (box(p, 1.5, .9, th), .6), rod=lambda p, th: (box(p, .3, .1, .3+th), .1))
def motion(case, rho=1., n=32., fine=1., form='all', L=1., free=0, den=1., w=0., V=1.):
    """drive at V along a line (angle .35), spin w; or free spin / free body from a start speed; lattice cell 1, viscosity 1, n steps a cell"""
    cfg = FO[form]; o = O+[.13, .07]; dt = 1/n/V; an = .35 if case != 'side' else 0.; d = np.array([np.cos(an), np.sin(an)]); p = np.array([-.55, .11]); th = 0.; q = np.array([V*d[0], V*d[1], w]); t0 = time.time(); N = int(round(L*n))
    def space(p, th, old):
        b, z = CASES[case](p, th); return Space([Src(lev(z)*fine, b)], [cont(), b], cfg, o, 9, old=old, rho=rho).matrices().bodymass([den*rho])
    S = space(p, th, None); S.resist(); u = S.u@q; E = .5*u@S.MM@u; F = []; up = 0.; nup = 0; fm = np.zeros(2); mb = []; ev = []; sp0 = q[2]; vol = 0.; res = 0.
    for k in range(N):
        ut = S.transport(u, dt); fm = S.fm; q0 = u[2*S.ns:]; p = p+dt*(V*d if free != 2 else q0[:2]); th = th+dt*q0[2]; old = S; S = space(p, th, old)
        c = old.at(S.X, [ut])[0]; r = S.rho*(S.V[0].T@(S.W*c[:, 0])+S.V[1].T@(S.W*c[:, 1])); r[2*S.ns:] += S.mb[2*S.ns:]*ut[2*old.ns:]; K = S.MM/dt+S.A
        fr = np.arange(S.N) if free == 2 else np.r_[np.arange(2*S.ns), S.N-1] if free == 1 else np.arange(2*S.ns); hd = np.setdiff1d(np.arange(S.N), fr); u = np.zeros(S.N); u[hd] = q[hd-2*S.ns]
        x, pr = S.kkt(K, fr)((r/dt-K@u)[fr][:, None], -(S.B@u)[:, None]); u[fr] = x[:, 0]; f = K@u-r/dt+S.B.T@pr[:, 0]; f = f[2*S.ns:]; F.append(f); res = max(res, S.res)
        E1 = .5*u@S.MM@u; w_ = dt*f@u[2*S.ns:]; g = (E1-E-w_)/max(E, 1e-300); nup += g > 1e-9; up = max(up, g); E = E1; vol = max(vol, np.abs(S.volR@u).max()); mb.append(np.hypot(*fm)); ev.append(int(S.has.sum())*1000+int((S.cnt > 1).sum())); q1 = u[2*S.ns:]
        if k % 64 == 0: print('#', k, np.round(f, 4), np.round(q1, 5), 'g %.1e' % g, len(S.W), round(time.time()-t0), file=sys.stderr, flush=True)
        if not np.isfinite(E): break
    F = np.array(F); m = min(max(int(.2*N), 2), N-2); Fm = np.sqrt(np.mean(F[m:, :2]**2)*2)+1e-300; dF = np.hypot(*np.diff(F[m:, :2], axis=0).T)/Fm; h_ = np.sort(dF)[::-1]
    import one; out(CR=one.CR, REACH=one.REACH, WIDE=one.WIDE, case=case, fine=fine, rho=rho, n=n, form=form, free=free, w=w, den=den, steps=len(F), Fm=Fm, jump=h_[0], jump5=h_[min(4, len(h_)-1)], med=np.median(dF), at=int(np.argmax(dF))+m, up=up, nup=nup, fm=float(np.max(mb)/Fm), fmmean=float(np.mean(mb)/Fm), spin=q1[2], vel=q1[:2], vol=vol, res=res, sec=time.time()-t0)
    np.save(f'F_{case}_{rho}_{n}_{form}_{free}.npy', F)
def film3(k):
    kind, b, s = scene(k); o = frame(k); rec = dict(k=k, kind='film3', shape='discs' if isinstance(b[0], Disc) else 'boxes'); er = lambda A: float(np.max(np.abs((A-R)/np.outer(d, d))))
    R = solve(b, s, dict(ALL, fade=0, own=0, tie=0), o, .5, .4, ng=9)[0]; d = np.sqrt(np.diag(R)); rec['diag'] = d**2; rec['ref_all'] = er(solve(b, s, dict(ALL, fade=0), o, .5, .4, ng=11)[0])
    for f in ('all', 'xown', 'xl', 'pres'):
        for ng in (5, 7, 9, 12): rec[f'{f}{ng}'] = er(solve(b, s, FO[f], o, ng=ng)[0])
    out(**rec)
def rest2(k):
    """small bodies with the ramp outside the rule's own cells; seals with more points; films against the closed law"""
    import one
    kind, b, s = scene(k); o = frame(k)
    if kind == 'film':
        A = solve(b, s, ALL, o)[0]; B = solve(b, s, ALL, o, .5, .5)[0]; n = b[1].c-b[0].c; n = n/np.hypot(*n); v = np.r_[-n, 0, n, 0]/2; F = [float(v@Q@v) for Q in (A, B)]
        if isinstance(b[0], Disc): g = np.hypot(*(b[1].c-b[0].c))-b[0].a-b[1].a; r = b[0].a*b[1].a/(b[0].a+b[1].a); law = 3*np.sqrt(2)*np.pi*(r/g)**1.5; kd = 'discs'
        else: g = abs((b[1].c-b[0].c)@b[0].N[0])-(b[0].L[1]+b[1].L[1])/2; law = (b[0].L[0]/g)**3; kd = 'boxes'
        out(k=k, kind=kd, g=g, law=law, F=F, ratio=[f/law for f in F]); return
    if kind == 'spin':
        R = solve(b, s, dict(ALL, fade=0), o, .25, .25)[0]; d = np.sqrt(np.diag(R)); rec = dict(k=k, kind=kind)
        for w in (1., 1.5, 2.): one.WIDE = w; A, S = solve(b, s, ALL, o); rec['w%g' % w] = [float(np.max(np.abs((A-R)/np.outer(d, d)))), len(S.tree.L)]
        one.WIDE = 1.; out(**rec)
    if kind == 'sealed':
        rec = dict(k=k, kind=kind, t=b[0].t)
        for ng in (4, 6, 9):
            for f in ('all', 'pres', 'xsplit'): A, S = solve(b, s, FO[f], o, ng=ng); sd = (S.X-b[0].c)@b[0].N[0] > 0; dv = (S.G[0]+S.G[3])@S.u[:, 3:5]; n_ = len(S.tree.L); P = np.bincount(S.a, sd, n_) > 0; M = np.bincount(S.a, ~sd, n_) > 0; m = (P & M)[S.a]; rec[f'{f}{ng}'] = float(max(np.abs(np.bincount(S.a[m]*2+sd[m], (S.W*dv[:, q])[m])).sum() for q in (0, 1))/(4*b[1].a))
        out(**rec)
if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'film3': [film3(k) for k in range(int(a[2]), int(a[3])) if k % 6 == 5]
    if a[1] == 'rest2': [rest2(k) for k in range(int(a[2]), int(a[3])) if k % 6 in (2, 3, 5)]
    if 1:
        import one
        for x in list(a):
            for q in ('CR', 'REACH', 'WIDE'):
                if x.startswith(q+'='): setattr(one, q, float(x[len(q)+1:])); a.remove(x); print('#set', q, x)
    if a[1] == 'rest': [rest(k) for k in range(int(a[2]), int(a[3])) if len(a) < 5 or k % 6 == int(a[4])]
    if a[1] == 'ev': [events(a[2], k) for k in range(int(a[3]), int(a[4]))]
    if a[1] == 'mo': kw = dict(x.split('=') for x in a[3:]); [motion(a[2], **{k: (v if k == 'form' else int(v) if k == 'free' else float(v)) for k, v in dict(kw, n=n).items()}) for n in kw.get('n', '32').split(',')]
