"""rf.py: fitted references for the flat cases (fe.py), two resolutions. python rf.py OUT suite i-list"""
import sys, json, os, time, numpy as np
import fe
def boxes(q, small, p):
    import ws
    X, Y, T = ws.tags(q['X'], q['Y'], q['boxes']); a, b = fe.lines(X, small, .3), fe.lines(Y, small, .3); ix, iy = np.searchsorted(X, (a[1:] + a[:-1]) / 2) - 1, np.searchsorted(Y, (b[1:] + b[:-1]) / 2) - 1; return fe.solve(a, b, T[np.ix_(ix, iy)], [tuple(m) for m in q['motions']], p, cen=q.get('cen', (0, 0)))
def fins(rc, rf, nf, dl, small, p):
    r = fe.lines([rc, rf, 1.], small, .3); w = 2 * np.pi / nf; th = np.unique(np.concatenate([k * w + np.concatenate([fe.lines([-dl, dl], small, .4), fe.lines([dl, w - dl], small, .4)[1:-1]]) for k in range(nf)] + [[2 * np.pi - dl]])); T = np.zeros((len(r) + 1, len(th) + 1), int); T[0] = 1; T[-1] = -1
    m = (th[1:] + th[:-1]) / 2; on = abs((m + w / 2) % w - w / 2) < dl; T[1:-1, 1:-1] = ((r[1:] + r[:-1]) / 2 < rf)[:, None] & on[None]; f = lambda r, t: (r * np.cos(t), r * np.sin(t)); J = lambda r, t: ((np.cos(t), -r * np.sin(t)), (np.sin(t), r * np.cos(t))); return fe.solve(r, th, T, [(1, k) for k in range(4)], p, True, f, J)
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); o = {}
    for i in eval(sys.argv[3]):
        q = None
        if sys.argv[2] != 'fin': import ws; q = ws.suite(sys.argv[2], i)
        z = []
        for s, p in ((.3, 4), (.1, 5)) if len(sys.argv) < 5 or q is None else ((.3, 4), (.15, 4)):
            t0 = time.time()
            if q: R, d = boxes(q, s * min(q.get('t_leaf', 1) * .125, .01), p)
            else: c = json.loads(sys.argv[4])[str(i)]; R, d = fins(*c, s * min(c[3], .01), p)
            z.append(R.tolist()); print(sys.argv[2], i, d, np.diag(R), '%.0fs' % (time.time() - t0), flush=True)
        o[i] = z; json.dump(o, open('out/%s.json' % sys.argv[1], 'w'))
