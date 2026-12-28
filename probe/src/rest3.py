"""one box at rest or one step into still fluid, resistance by point rule, and the second reading. python rest3.py out.json pose al h reach 'spec;spec'  spec: f4 (frozen way, n=4; f4s with one more shell), e1e-2[:q2]"""
import sys, json, time, resource, numpy as np, quad, pts3, lean
from poses import POSES
import poses
def main():
    out, pose, al, h, reach, specs = sys.argv[1], sys.argv[2], *[float(v) for v in sys.argv[3:6]], sys.argv[6].split(';'); more = eval(sys.argv[7], {}) if len(sys.argv) > 7 else {}; size = more.pop('room', (8, 6, 6)); ball = pose[:4] == 'ball'; c, half, R = POSES[pose] if not ball else (((3, 3, 3), (2.2, 3.05, 2.9))[pose == 'ballcar'], 1., None); rows = []; tru = None; count = more.pop('count', 0)
    room = lean.Room((0, 0, 0), size) if not ball else lean.RoundRoom((3, 3, 3), 3.); L = lean.lengths(1., al, h, least=1/16)
    for sp in specs:
        t = time.time(); b = lean.Box(c, half, R) if not ball else lean.Ball(c, half); k = dict(nang=more.get('nang', 40), rho=al, layers=L, reach=reach, gs=2, **{a: v for a, v in more.items() if a != 'nang'})
        m = lean.March(room, b, h, n=int(sp[1:].rstrip('s')), ntet=int(sp[1:].rstrip('s')) if ball else 4, tensor=2, inward=True, fine=(.25,) if sp.endswith('s') else (), **k) if sp[0] == 'f' else pts3.March(room, b, h, end=sp[0] == 'r', eps=float(sp[1:].split(':')[0]), q2=float((sp+':4').split(':')[1]), **k)
        sp_ = lean.Space(room, b, **m.arg)
        if count: n = sum(len(w) for _, _, w, _, _ in m.points(sp_, None)); print(pose, sp, 'points %.3f M' % (n/1e6), 'pieces', m.info.get('pieces'), 'time %.0f' % (time.time()-t), flush=True); continue
        K, M, r, MB, nb, sq = m.assemble(sp_); import scipy.sparse as S_; A = S_.csr_matrix(K+al*M); nf = sp_.nf; KR = A[:nf][:, nf:].toarray(); KK = A[nf:][:, nf:].toarray(); KK = KK+np.triu(KK, 1).T; t1 = time.time(); Y = m.solve(sp_, A, -KR); S = KK+KR.T@Y; x = np.concatenate([Y, np.eye(6)]); t2 = time.time()
        E1, b1, n1 = m.reading(sp_, x, al, 0) if sp[0] != 'f' else (S, {}, m.info['points'])
        if sp[0] != 'f': t3 = time.time(); E2, b2, n2 = m.reading(sp_, x, al, 1); t4 = time.time(); E3, _, n3 = m.reading(sp_, x, al, -2)
        else: t3 = time.time(); m.n += 1; m.ntet += ball; m.cache = {}; E2, b2, n2 = pts3.reading(m, m.points(sp_, None), sp_, x, al); t4 = time.time(); m.n -= 3; m.ntet -= 3*ball; m.cache = {}; E3, _, n3 = pts3.reading(m, m.points(sp_, None), sp_, x, al)
        tru = S if tru is None else tru; d = np.sqrt(np.diag(tru)); err = (S-tru)/d/d[:, None]; est = (E2-(E1 if sp[0] != 'f' else S))/d/d[:, None]
        e3 = (E3-(E1 if sp[0] != 'f' else S))/d/d[:, None]; q = dict(est3=np.diag(e3).tolist(), n3=n3, Sfull=S.tolist(), E1=np.asarray(E1).tolist(), E2=E2.tolist(), E3=E3.tolist(), spec=sp, S=np.diag(S).tolist(), err=np.diag(err).tolist(), est=np.diag(est).tolist(), errm=float(abs(err).max()), estm=float(abs(est).max()), n1=n1, n2=n2, unk=m.info['unknowns'], own=float(abs(E1-S).max()/abs(S).max()), t=[t1-t, t2-t1, t4-t3], mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, vol=m.info['volume']); rows.append(q)
        print(pose, 'al', al, 'h', h, sp, 'pts %.2f M unk %d' % (n1/1e6, q['unk']), 'S', np.round(np.diag(S), 3), 'err%', np.round(100*np.diag(err), 2), 'est%', np.round(100*np.diag(est), 2), 'n-2 %%: %s' % np.round(100*np.diag(e3), 2), 'cost n-2 %.2f' % (n3/n1), 'worst %.2f est %.2f own %.0e' % (100*q['errm'], 100*q['estm'], q['own']), 'set %.0f solve %.0f second %.0f s mem %.1f' % (*q['t'], q['mem']), flush=True); json.dump(dict(pose=pose, al=al, h=h, reach=reach, rows=rows), open(out, 'w'))
if __name__ == '__main__': main()
