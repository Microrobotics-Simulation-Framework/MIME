"""Stuff brought in through an open end: channel 6 x 3, pushed by pressure, box held in the way; slow flow. python open.py OUT hc=.25 spread=.01"""
import sys, json, numpy as np, mscene as ms, mform_r6uni as mf, field as Fd, carry as Ca, leanb as L
a = dict(hc='.25', spread='.01', dt='.1', T='1.5', law='share', p='16')
def main(out, kw):
    a.update(kw); dt, hc, D = float(a['dt']), float(a['hc']), float(a['spread']); W, H = 6., 3.; room = np.array([[0, 0], [W, 0], [W, H], [0, H]]); box = ms.bar(2.4, 1.3, 1.2, .8, .4); sc = ms.scene('o', room, [(box, ms.mat(None))], open=[1, 3], given=[[0., 0., 0.]], extra=[], drive=[dict(side=3, p=float(a['p']))], th=0., sh=(0, 0)); r = mf.solve(sc)
    def u(X): Y = X.copy(); Y[:, 0] = np.clip(Y[:, 0], 1e-9, W-1e-9); return r.flow(Y)[-1]                      # beyond an open end: the speed at the end
    g, w = np.polynomial.legendre.leggauss(12); y = np.concatenate([(k+(g+1)/2)*.25 for k in range(12)]); w = np.tile(w*.125, 12); Q = [float(w@u(np.c_[np.full(len(y), x), y])[:, 0]) for x in (0., 4.5, W)]; print('flux at three places', Q, flush=True)
    G = Fd.Field([room, box], hc, (0., 0.)); X0, Xm = Ca.foot(G.X, u, dt); ins = (X0[:, 0] > 0); res = dict(args=dict(a), Q=Q, rows=[]); laws = ['quad', 'mix', 'share']; st = {k: (lambda X: 0*X[:, 0]) for k in laws}; tin = 0.
    share_in = float(G.W[~ins].sum())/dt; print('volume whose foot lies before the entrance, a unit time', share_in, 'in box', int(L.inpoly(X0, box).sum()))
    for i in range(int(round(float(a['T'])/dt))):
        r_ = dict(t=(i+1)*dt)
        for k in laws:
            c = Ca.carry(dict(kind='mass', read=st[k], port=lambda X: 1.+0*X[:, 0]), X0, None, ins); p, it, ps, ch = G.step(k, c, dt, D); st[k] = G.value(k, p); v = st[k](G.X); r_[k] = dict(total=float(G.W@v), lo=float(v.min()), hi=float(v.max()), it=it, end=float(v[G.X[:, 0] > W-.3].max()))
        res['rows'].append(r_); print('%.2f in %.5f' % (r_['t'], Q[0]*r_['t']), ' '.join('%s %.5f (%.3f %.3f) end %.4f it %d;' % (k, *[r_[k][z] for z in ('total', 'lo', 'hi', 'end', 'it')]) for k in laws), flush=True); json.dump(res, open(out, 'w'))
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))
