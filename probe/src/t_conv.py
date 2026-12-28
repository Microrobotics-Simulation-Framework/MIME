"""own error of the reference: each scene on meshes q and q/2"""
import sys, time, json, mscene as ms, mref, numpy as np
def rms(a): return float(np.sqrt((a**2).sum(2).mean()))
def worst(P, R):
    w, V = np.linalg.eigh((R+R.T)/2); k = w > 1e-7*w.max(); Q = V[:, k]/np.sqrt(w[k]); e = np.linalg.eigvalsh(Q.T@((P+P.T)/2)@Q)-1; return e
def compare(sc, a, b):
    m = len(sc['loads']); nl = any(x['n'] != 1 for x in [sc['fluid']]+[c['mat'] for c in sc['bodies']]); o = {}
    if m: d = np.diag(a['P'])/np.diag(b['P'])-1; o['single'] = float(d[abs(d).argmax()]); e = d if nl else worst(a['P'], b['P']); o['mix'] = float(e[abs(e).argmax()])
    if abs(b['W']) > 1e-12: o['W'] = a['W']/b['W']-1
    if abs(b['F']).sum() > 0: o['F'] = float(abs(a['F']-b['F']).max()/abs(b['F']).max())
    c = [j for j in range(m+1) if rms(b['A'][j:j+1]) > 1e-12]; o['flow'] = max([rms(a['A'][j:j+1]-b['A'][j:j+1])/rms(b['A'][j:j+1]) for j in c], default=0.); o['near'] = max([rms(a['B'][j:j+1]-b['B'][j:j+1])/rms(b['B'][j:j+1]) for j in c], default=0.) if b['B'].shape[1] else 0.
    if len(sc['bodies']): s = [max(abs(b['vol'][:, j]).max(), .1*np.sqrt((b['B'][j]**2).sum(1)).max()) or 1. for j in range(m+1)]; o['vol'] = float((abs(a['vol']-b['vol']).max(0)/s).max())
    for x, y in zip(a['div'], b['div']):
        if x is not None: q = np.sqrt((y**2).mean(1)); o['div'] = [round(float(v), 4) for v in (np.sqrt(((x-y)**2).mean(1))/np.maximum(q, 1e-3*q.max()))]
    return o
if __name__ == '__main__':
    O = ms.openset(); q = float(sys.argv[1])
    for a in sys.argv[2:] or O:
        t = time.time(); z = []
        for f in (q, q/2): r = mref.Ref(O[a], f); z.append(mref.sample(O[a], r))
        print(json.dumps(dict(scene=a, tris=len(r.T), res=r.res, sec=round(time.time()-t, 1), **{k: (float('%.2e' % v) if not isinstance(v, list) else v) for k, v in compare(O[a], *z).items()})), flush=True)
