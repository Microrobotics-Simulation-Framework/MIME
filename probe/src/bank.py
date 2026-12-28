"""The scene bank at rest: lattice splines x wall factor + wall sets. python bank.py OUT kind=.. g=.. h=.. forms=NAME[/reach=2/least=.0625/ratio=4/set=Lay/nq=8/ridge=1e-13/p=2/wk=2],.. [NL=6] [rank=1]
NAME: cut (reach 2 cells), long (cut-off sent to infinity). Rows: least and largest error of any mixture, %"""
import sys, json, time, numpy as np, slim, scene, lay, iface
from slim import Case, REF, err, names
LAT = [(25., .37, .21), (0., .05, .62), (0., .5, .9), (45., .71, .13), (12., .93, .48), (0., .24, .33)]
def one(kind, g, h, il, f, rank=False):
    nm, *z = f.split('/'); q = dict(reach='2', least='.0625', ratio='4', set='Lay', nq='8', ridge='1e-13', p='2', wk='2', top='.5'); q.update(w.split('=') for w in z); F = lambda k: float(q[k]); th, sx, sy = LAT[il]; t = time.time()
    slim.LAY[:] = lay.lengths(0., h, F('ratio'), F('least'), F('top')) if q['set'][:5] == 'split' or 'l*' in slim.SETS[q['set']] else []; slim.QK['k'] = F('wk'); PP = scene.scene(kind, g); PP = [PP[0]] + list(PP[1]); need = names(q['set'], len(PP)) if q['set'][:5] != 'split' else ['c'] + [w for i in range(len(PP)) for j in range(len(slim.LAY)) for w in (['L%s%d_%d' % ('abcdefgh'[i], j, m) for m in range(2 if slim.PAIR and len(PP[i]) == 4 else len(PP[i]))] if i or q['set'] == 'splitR' else ['la%d' % j])]
    r = dict(); r = dict(kind=kind, g=g, h=h, lat=il, form=f + slim.PAIR, sets=len(need))
    try:
        C = Case(kind, g, h, need, p=int(F('p')), D=F('reach'), abs_D=1e3 if nm == 'long' else None, th=th, sh=(sx, sy), nq=int(F('nq')), small=.1); R, n = C.solve(need, F('ridge')); r.update(e=err(R, REF[kind, g], kind), n=n, pts=C.npt, held=iface.held(C.K))
        if rank: w = np.linalg.eigvalsh(C.last); r.update(low=[int((w < e).sum()) for e in (1e-14, 1e-13, 1e-12, 1e-10, 1e-8, 1e-6)], top=float(w[-1]))
    except Exception as x: r['stop'] = repr(x)[:120]
    r['t'] = round(time.time() - t, 1); return r
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[2:]); out = open(sys.argv[1], 'a')
    for kind in kw['kind'].split(','):
        for g in map(float, kw['g'].split(',')):
            if (kind, g) not in REF: continue
            for h in map(float, kw['h'].split(',')):
                for il in (map(int, kw['L'].split(',')) if 'L' in kw else range(int(kw.get('NL', 6)))):
                    for f in kw['forms'].split(','): r = one(kind, g, h, il, f, int(kw.get('rank', 0))); out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)
