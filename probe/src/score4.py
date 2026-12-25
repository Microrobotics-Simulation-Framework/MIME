"""score4.py out.jsonl [diag] fam:i ..: as score3.py for two rooms joined by a narrow channel, the flux through the channel taken at ONE lattice plane:
the sum of a room's rows is formed, entries of functions that live wholly on one side are zero by construction and set to zero (in doubles they are noise as large as the flux
itself), and one mean row on each side makes place for it."""
import sys, json, numpy as np, scipy.sparse as sp
import score, score2
class Direct4(score2.Direct2):
    def __init__(s, R, G, eps=1e-10):
        S = score2.CUR[0]; dc = S.dc; cen = np.array([l.x0 + .5 for l in dc.leaves]); e = np.array(dc.edges); best = None
        for d in range(3):
            for p in range(-4, 5):
                a = cen[:, d] < p; c = int((a[e[:, 0]] != a[e[:, 1]]).sum())
                if best is None or c < best[0]: best = (c, d, p, a)
        c, d, p, a = best; assert c <= 4, 'no channel'; nr = np.asarray(abs(S.G).sum(1)).ravel(); y = np.zeros(4 * S.nl); y[::4] = np.where(a, 1 / dc.m00, 0); g = np.asarray(S.G.T @ y).ravel(); L = S.l.S; ia = np.asarray(L.T @ a.astype(float)).ravel(); al = np.asarray(L.T @ np.ones(S.nl)).ravel(); both = (ia > 0) & (ia < al); noise = float(np.linalg.norm(g[~both])); val = float(np.linalg.norm(g[both])); g = np.where(both, g, 0) / val
        vol = np.array([l.vol for l in dc.leaves]); far = abs(cen[:, d] - p); ra = int(np.argmax(np.where(a, vol + far, -1))); rb = int(np.argmax(np.where(~a, vol + far, -1))); s.keep = np.setdiff1d(np.arange(4 * S.nl), [4 * ra, 4 * rb]); score2.LAST['plane'] = [c, d, p, val, noise]; print('channel faces, axis, plane, size of the flux row, noise in it', score2.LAST['plane'], flush=True); s.f = g[None]
        super().__init__(R, sp.vstack([G[s.keep], sp.csr_matrix(s.f)]).tocsr(), eps)
        s.W = np.zeros((1, 4 * S.nl))
    def __call__(s, b, g=None, it=25): return super().__call__(b, None if g is None else np.vstack([g[s.keep], np.zeros((1, g.shape[1]))]))
if __name__ == '__main__':
    a = sys.argv[2:]
    if a[0] == 'diag':
        import diag
        score2.Direct2 = Direct4
        for c in a[1:]:
            try: diag.go(sys.argv[1], c); print(score2.LAST, flush=True)
            except Exception as E: import traceback; traceback.print_exc()
    else:
        score.setup = score2.setup; score.Direct = Direct4
        for c in a:
            try: score.go(sys.argv[1], c); print('near', c, score2.LAST, flush=True)
            except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(case=c, error=repr(E)[:300])) + '\n')
