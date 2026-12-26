"""Many single tries: random nets, random places and rates, random step; a try that the rule would take is scored against the exact motion.
python st.py OUT seed=1 secs=1200 fams=V,X,F,C,B acc=1e-2"""
import sys; from lo import *; import cs, collections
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
            d1 = far(q.x, wh.x); d2 = ripple(wh, q.v - wh.v)
            for acc in accs:
                al = acc*S.size
                if max(d1, d2) > al: C[f, 'refused by difference'] += 1; continue
                z, vz, own, nt = truth(r, h, al/20)
                if z is None: C[f, 'taken, truth not settled'] += 1; continue
                e = far(q.x, z)/al; mv = far(z, r.x)/al; C[f, 'taken'] += 1; C[f, 'taken, moved over 10'] += mv > 10; hist[min(int(e*2), 20)] += 1; C[f, 'over 1'] += e > 1; C[f, 'over 3.5'] += e > 3.5
                if e > 2: bad.append(dict(f=f, k=k, rep=rep, acc=acc, h=h, hw=h*w.min(), err=e, d1=d1/al, d2=d2/al, move=mv, own=own/al, dist=far(q.x, r.x)/al)); print('BAD', bad[-1], flush=True)
    for a in sorted(C): print(a, C[a])
    print('errors in half allowances', dict(sorted(hist.items()))); json.dump(dict(C=[[*a, int(b)] for a, b in C.items()], bad=bad), open(sys.argv[1] + '.json', 'w'), default=float)
