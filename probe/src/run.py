"""run.py OUT CASE ARM... : arms none | HOW,THETA,RINGS,SHARE[,both|out]. The small-memory solver with and without the soft coarse part; true errors against a direct solve."""
import json, os, sys, time, traceback
import numpy as np
out, case, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
BOTH = os.environ.get('BOTH', '1') == '1'
LIM = int(os.environ.get('LIMIT', 130))
import scenes4
scenes4.setup(case)
TH = case.startswith('th:')
sys.argv = ['core.py', out, case, '--loads', 'body,lift']
import core, lean
from core import WDisc, FaceMap, nr
from levels import leaf_level
import soft, lsoft, loop4
os.makedirs(out, exist_ok=True)
rec, t0 = dict(case=case, arms=[]), time.time()
Y = WDisc(scenes4.make(case), 'wet'); Y.assemble(); P = FaceMap(Y)
f, d, names, _ = core.loads(Y, P)
A, lev = Y.sparse_root(), leaf_level(Y)
U, inf = core.truth(Y, P, A, lev, f, *d)
fn = nr(f)
size = nr(A @ U)
rec.update(n=Y.n, leaves=Y.nl, ref=inf['last'], smallest=min(l.vol / l.h**3 for l in Y.leaves))
print(case, 'leaves', Y.nl, 'n', Y.n, 'ref', max(inf['last']), '%.0f s' % (time.time() - t0), flush=True)
del A, lev, P, Y
Yn = lean.LDisc(scenes4.make(case)); Yn.assemble(); Pn = lean.face_map(Yn, FaceMap)
E, B = [], {}
for q in Yn.plan:
    E.append(q[2] if not E else (E[-1] @ q[2]).tocsr())
for a in arms:
    if a != 'none' and ','.join(a.split(',')[:4]) not in B:
        h, th, ri, sh = a.split(',')[:4]; t = time.time()
        ee = E[:int(os.environ.get('MERGES', 9))]; B[','.join((h, th, ri, sh))] = b = lsoft.Soft(Yn, Pn, ee, float(th), int(ri), float(sh)) if h == 'lean' else soft.Soft(Yn, Pn, ee, float(th), int(ri), h, float(sh))
        if h == 'lean': b.st['bytes'] = b.bytes()
        print('  ', a, b.st, '%.0f s' % (time.time() - t), flush=True)
del E
S = lean.LSlots(Yn)
size_of = lambda x: x.data.nbytes + x.indices.nbytes + x.indptr.nbytes
rec['bytes'] = by = dict(roots=sum(R.a.nbytes for R in S.roots if R is not None), patches=sum(q[2].a.nbytes for v in S.lv for q in v.patches) + S.last.a.nbytes, transfers=sum(m[2].nbytes for v in S.lv for m in v.M) + sum(size_of(v.P2) for v in S.lv), lists=sum(c.nbytes for c in S.cols), **Pn.bytes_kept())
by['all'] = sum(by.values()); print('   bytes', by, flush=True)
one = S.cycle
if 'SKIP' in os.environ: S.skip = int(os.environ['SKIP']); print('control: patches of level', S.skip, 'left out')
for a in arms:
    if a == 'none':
        S.cycle = one
    else:
        b = B[','.join(a.split(',')[:4])]; how = (a.split(',') + ['both'])[4]
        def both(r, b=b):
            if not b.m: return one(r)
            back = Pn.back if a.startswith('raw') else (lambda z: z)
            x = back(b(r))
            x = x + one(Pn.rest(r - S.KE(x)[0]))
            return x + back(b(Pn.rest(r - S.KE(x)[0])))
        S.cycle = both if how == 'both' else (lambda r, b=b: one(r) + (b(r) if b.m else 0))
    for k in ([[j] for j in range(len(names))] if TH else [list(range(6))]):
        try:
            x, H, hit, hit2 = loop4.loop4(S, Yn, Pn, f[:, k], (d[0][:, k], d[1][:, k]), LIM, fn[k], BOTH, (U[:, k], size[k]))
            e = [float(max(h['err'])) for h in H]
            first = lambda t: next((i for i, z in enumerate(e) if z < t), None)
            r = dict(arm=a, load=names[k[0]] if TH else 'six', stop=hit, old=hit2, ran=len(H) - 1, err=e[hit if hit is not None else -1], last=e[-1], floor=min(h['whole'] for h in H), force=[h['force'] for h in H], wholes=[h['whole'] for h in H], energy=[h['energy'] for h in H], e6=first(1e-6), e8=first(1e-8), rows=H[-1]['rows'], whole=float(H[-1]['whole']), neg=any(h['neg'] for h in H), errs=e)
        except Exception as z:
            traceback.print_exc(); r = dict(arm=a, fail=repr(z)[:200])
        r['st'] = {} if a == 'none' else b.st
        rec['arms'].append(r)
        if 'SKIP' in os.environ and 'errs' in r: print('   readings under 1e-8 while the true error is over 1e-6: energy', sum(x < 1e-8 and y > 1e-6 for x, y in zip(r['energy'], r['errs'])), 'force', sum(x < 1e-8 and y > 1e-6 for x, y in zip(r['force'], r['errs'])), 'load', sum(x < 1e-8 and y > 1e-6 for x, y in zip(r['wholes'], r['errs'])))
        print('%-20s %-18s %-5s stop %s old stop %s err %.1e (1e-6 at %s, 1e-8 at %s) rows %.0e neg %s whole least %.0e' % (case, a, r.get('load'), r.get('stop'), r.get('old'), r.get('err', np.nan), r.get('e6'), r.get('e8'), r.get('rows', np.nan), r.get('neg'), r.get('floor', np.nan)), flush=True)
rec['wall'] = time.time() - t0
json.dump(rec, open('%s/%s.json' % (out, case.replace(':', '_')), 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('done %.0f s' % (time.time() - t0))
