"""plane, at rest or one step into still fluid: resistance against point count, and the second reading. python rest2.py out.json kind gap a h 'spec;spec'   spec: n12 | e1e-3"""
import sys, json, time, numpy as np, leanb as L, pts, rscn
def get(kind, g):
    if kind == 'blade3': return rscn.rect(0, 6., 0, 5.), [rscn.rect(2.9985, 3.0015, g, g+2.)], [0]
    if kind == 'disc': return rscn.rect(0, 6., 0, 5.), [L.ring((2.3, .8+g), .8)], [0]
    if kind == 'rnd':                                                              # g: seed. one or two bodies of random size (thickness .003 to 1), turn and gap (.003 to 1)
        r = np.random.default_rng(int(g)); W, H = r.uniform(4, 6.5), r.uniform(3.5, 5); room = rscn.rect(0, W, 0, H); B = []; lx = r.uniform(.6, 2.2); ly = min(lx, 10**r.uniform(-2.5, 0)); gap = 10**r.uniform(-2.5, 0); th = r.choice([0., r.uniform(0, np.pi)]); q = rscn.turn(rscn.rect(-lx/2, lx/2, -ly/2, ly/2), th, np.zeros(2)); q = q+[W*r.uniform(.4, .6), gap-q[:, 1].min()]
        if r.random() < .3: rr = lx/2; q = L.ring((W/2, gap+rr), rr)
        B = [q]
        if r.random() < .4: l2 = r.uniform(.5, 1.2); t2 = min(l2, 10**r.uniform(-2, 0)); p = rscn.turn(rscn.rect(-l2/2, l2/2, -t2/2, t2/2), r.choice([0., r.uniform(0, np.pi)]), np.zeros(2)); p = p+[W*r.uniform(.4, .6), q[:, 1].max()+10**r.uniform(-2.5, -.5)-p[:, 1].min()]; B += [p] if p[:, 1].max() < H-.05 else []
        return room, B, [0]
    return rscn.scene(kind, g)
def run(out, kind, g, a, h, specs, **k):
    C0, B, mv = get(kind, g); P = [C0]+[np.array(b, float) for b in B]; ref = [b.mean(0) for b in P[1:]]; off = (.137, .211) if kind != 'rnd' else tuple(np.random.default_rng(int(g)+10**6).uniform(0, h, 2)); Ls = L.lengths(h, a); rows = []; tru = None
    for sp in specs:
        t = time.time(); r = pts.Rule(None, int(sp[1:])) if sp[0] == 'n' else pts.Rule(float(sp[1:]), Ls=Ls, count=pts.alive(P, Ls, h) if sp[0] == 'c' else None); L.quad = r; S = L.Space(P, ref, off, h, a, Ls=Ls, **k); C, R = S.solve(np.eye(3*S.nb)); t1 = time.time()
        (E1, _, _, n1), (E2, _, _, n2) = pts.second(S, r, C); d = np.sqrt(abs(np.diag(R))); tru = R if tru is None else tru; dt = np.sqrt(np.diag(tru)); err = (R-tru)/dt/dt[:, None]; est = (E2.sum(0)-E1.sum(0))/d/d[:, None]
        q = dict(spec=sp, npt=n1, npt2=n2, tiles=len(r.T), err=np.diag(err).tolist(), est=np.diag(est).tolist(), errm=float(abs(err).max()), estm=float(abs(est).max()), R=np.diag(R).tolist(), n=S.n, own=float(abs(E1.sum(0)-R).max()/abs(R).max()), nmean=float(r.N.mean()), t=t1-t, t2=time.time()-t1); rows.append(q)
        print('%-8s %-6g a%-7g h%-4g %-8s pts %7d tiles %5d n %4.1f | err%% %s | est%% %s | worst %.2g est %.2g own %.0e t %.0f %.0f' % (kind, g, a, h, sp, n1, len(r.T), q['nmean'], np.round(100*np.diag(err), 3), np.round(100*np.diag(est), 3), 100*q['errm'], 100*q['estm'], q['own'], q['t'], q['t2']), flush=True)
        json.dump(dict(kind=kind, g=g, a=a, h=h, rows=rows), open(out, 'w'))
if __name__ == '__main__':
    k = dict(z.split('=') for z in sys.argv[7:]); k = {a: int(b) for a, b in k.items()}; run(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6].split(';'), **k)
