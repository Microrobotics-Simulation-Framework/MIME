"""long references with ale.py (mended for long ways): python aref.py OUT scene=td rho=25 lev=a"""
import sys, json, numpy as np, ale, scenes as sn
def mid(sc, a, T):
    B = sc['bodies']; Q0 = np.array([[*b['c'], b['th']] for b in B], float)
    if not any('free' in b for b in B): P = [np.array([sn.pose(b, t) for b in B]) for t in np.linspace(0, T, 41)]; return ((np.min(P, 0)+np.max(P, 0))/2).tolist()
    G = Q0+np.array([[.45*T, 0, np.pi/4 if len(B[0]['shape']) > 2 else 0]]); r = ale.path(sc, dict(a, p='3', h='2', lay='.5', dt='.4', q='2', t1='1e-2'), G.tolist(), T, False)['rows']; Q = np.array([z['Q'] for z in r]); return ((Q.min(0)+Q.max(0))/2).tolist()
if __name__ == '__main__':
    k = dict(z.split('=') for z in sys.argv[2:]); lev = k.pop('lev', 'b'); L = dict(a=dict(dt='.2', h='1', lay='.15'), b=dict(dt='.1', h='1', lay='.15'), c=dict(dt='.1', h='.7', lay='.09'), d=dict(dt='.05', h='.7', lay='.09'))[lev]
    a = dict(ale.A, q='1.3', t1='2e-3', eps='.02', p='4'); a.update(L); a.update(k); sc = sn.scene(a['scene'], float(a['rho'])); T = float(a['T'] or sc['T'])
    if len(sc['bodies'][0]['shape']) > 9: a['eps'] = '.6'
    m = mid(sc, a, T); print(a, 'rho', sc['rho'], 'middle', np.round(m, 3).tolist(), flush=True); r = ale.path(sc, a, m, T)
    for z in r['rows']: z['F'] = np.round(z['F'], 7).tolist()
    r.update(args=a, scene=sc, method='ale', lev=lev); json.dump(r, open(sys.argv[1], 'w')); print('done', round(r['sec']), 's')
