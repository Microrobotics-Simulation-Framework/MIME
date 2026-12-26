"""Many single tries: random nets, random places and rates, random step; a try that the rule would take is scored against the exact motion.
python st.py OUT seed=1 secs=1200 fams=V,X,F,C,B acc=1e-2"""
import sys; from lo import *; import cs, collections
import numba as nb
@nb.njit(cache=True)
def verlet(x0,v0,T,n,B,il,K,w,m,c,load,free,nn,d):
    x=x0.copy(); v=v0.copy(); F=np.empty(x.size); A=np.empty((x.size,x.size)); h=T/n; X=x.reshape(nn,d)
    a1=1/(2-2**(1/3)); a0=1-2*a1; P=np.zeros(len(B))
    for i in range(n):
        for a in (a1,a0,a1):
            q=a*h; x+=q/2*v; X=x.reshape(nn,d); asm(X,X,B,il,K,P,w,0.,0,F,A); g=(load-F)/m*free
            e=np.exp(-c*q); v=v*e+(g*(1-e)/c if c>0 else g*q); x+=q/2*v
    return x,v
if __name__ == '__main__':
    np.seterr(all='ignore'); kw = dict(a.split('=') for a in sys.argv[2:]); sd = int(kw['seed']); cs.SEED = 5000000 + sd; rng = np.random.default_rng([31, sd]); t0 = time.time(); fams = kw.get('fams', 'V,X,F,C,B').split(','); accs = [float(a) for a in kw.get('acc', '1e-2').split(',')]; C = collections.Counter(); bad = []; hist = collections.Counter(); k = 0
    while time.time() - t0 < float(kw.get('secs', 1200)):
        f = fams[k % len(fams)]; k += 1
        try: S, x, v, h0, N, info = make(f, k)
        except Exception: C[f, 'nocase'] += 1; continue
        w1 = 2*np.pi/h0
        for rep in range(12):
            w, V = S.waves(x); w = np.maximum(abs(w), abs(w)[abs(w) > 1e-4*abs(w).max()].min()); a = rng.standard_normal(len(w))*10**rng.uniform(-2.5, 0)*S.size/w*w.min(); b = rng.standard_normal(len(w))*10**rng.uniform(-2.5, 0)*S.size*w.min(); nr = V/np.abs(V).max(0); y = x + (nr @ a).reshape(x.shape)*.5; u = nr @ b + v.ravel()
            if low(y, S.B, S.il, S.w) < .1: continue
            h = 10**rng.uniform(-1.5, 1.)*2*np.pi/w.min(); r = St(S, y, u, h/4); W = collections.Counter(most=0); r = one(r, h/4, False, W)
            if r is None: C[f, 'nostart'] += 1; continue
            C[f, 'tries'] += 1; wh = one(r, h, True, W); p = one(r, h/2, True, W) if wh else None; q = one(p, h/2, True, W) if p else None
            if q is None: C[f, 'refused by matrix or unsettled'] += 1; continue
            d1 = far(q.x, wh.x); d2 = ripple(wh, q.v - wh.v); d3 = h/2*far((q.v*(S.m > 0)).reshape(x.shape), (wh.v*(S.m > 0)).reshape(x.shape))
            for acc in accs:
                al = acc*S.size
                if max(d1, d2) > al: C[f, 'refused by difference'] += 1; continue
                z, vz, own, nt = truth(r, h, al/20)
                if z is None: C[f, 'taken, truth not settled'] += 1; continue
                e = far(q.x, z)/al; mv = far(z, r.x)/al; C[f, 'taken'] += 1; C[f, 'taken, moved over 10'] += mv > 10; hist[min(int(e*2), 20)] += 1; C[f, 'over 1'] += e > 1; C[f, 'over 3.5'] += e > 3.5
                if d3 <= al: C[f, 'plain rates: taken'] += 1; C[f, 'plain rates: taken, moved over 10'] += mv > 10; C[f, 'plain rates: over 3.5'] += e > 3.5
                if e > 3.5 and (S.m > 0).all():
                    lm = S.waves(r.x)[0].max(); n = int(min(4e6, max(2e4, 60*lm*h))); zz = verlet(r.x.ravel().copy(), r.v.copy(), h, n, S.B, S.il, S.K, S.w, S.m, S.c, S.L(r.t), S.free*1., len(x), S.dim)[0].reshape(x.shape); C[f, 'second truth agrees (to 5 %)'] += abs(far(q.x, zz)/al - e) < .05*e; C[f, 'second truth differs'] += not abs(far(q.x, zz)/al - e) < .05*e
                if e > 2: bad.append(dict(f=f, k=k, rep=rep, acc=acc, h=h, hw=h*w.min(), err=e, d1=d1/al, d2=d2/al, d3=d3/al, move=mv, own=own/al, dist=far(q.x, r.x)/al)); print('BAD', bad[-1], flush=True)
    for a in sorted(C): print(a, C[a])
    print('errors in half allowances', dict(sorted(hist.items()))); json.dump(dict(C=[[*a, int(b)] for a, b in C.items()], bad=bad), open(sys.argv[1] + '.json', 'w'), default=float)
