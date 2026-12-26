"""python run.py OUT H 'plate:.1,foil:.3' 'mode=n' 'mode=fr' ... : error of the worst mixtures (%), low / high, and of push, slide, spin of each body"""
import sys, json, time, os, numpy as np, near, vform, geo
from hard import work
from scipy.linalg import eigh
REF = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref.json'))); BASE = dict(vform.OPT)
def opt(q):
    vform.OPT.update(BASE)
    for z in q.split(): k, v = z.split('='); vform.OPT[k] = type(BASE[k])(v if isinstance(BASE[k], str) else float(v))
if __name__ == '__main__':
    F = near.FORMS['V'](); O = []; off = np.array(eval(os.environ.get('OFF', '[.37,.21]')))
    for z in sys.argv[3].split(','):
        k, g = z.split(':')
        if k[:4] == 'held': off = np.array(json.load(open(k+'.json'))[int(g)]['off'])
        for q in sys.argv[4:]:
            opt(q); t = time.time(); sc = geo.make(k, float(g)); nb = len(sc['solids'])
            try: R = work(F, sc, nb, float(sys.argv[2]), off)
            except Exception as e: print(k, g, q, 'STOP', repr(e)[:200], flush=True); continue
            r = dict(scene=k, gap=float(g), h=float(sys.argv[2]), arm=q, off=off.tolist(), R=R.tolist(), unk=F.info['unknowns'], rows=F.info['rows'], res=F.info['res'], pts=F.info['points']); s = ''
            if z in REF: B = np.array(REF[z]['R']); w = 100*(eigh((R+R.T)/2, (B+B.T)/2, eigvals_only=True)-1); r.update(low=w[0], high=w[-1], diag=(100*(np.diag(R)/np.diag(B)-1)).tolist()); s = 'low %7.2f high %7.2f ' % (w[0], w[-1])+str(np.round(r['diag'], 1))
            O.append(r); json.dump(O, open(sys.argv[1], 'w')); print('%-6s %-5s h %-5s %-22s %s unk %d rows %d res %.0e %.0fs' % (k, g, sys.argv[2], q, s, r['unk'], r['rows'], r['res'], time.time()-t), flush=True)
