"""paths of own.py against the fitted reference: kind, number, seed, steps a cell (list), step weights (list), lattice shift; long ways use fewer steps"""
import sys, json, time, traceback
import numpy as np, iface, measure, own, present, pr, ref
def out(**k): print(json.dumps({a: (np.asarray(b).tolist() if isinstance(b, (np.ndarray, np.generic)) else b) for a, b in k.items()}), flush=True)
kd, j, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); NS = [int(x) for x in sys.argv[4].split(',')]; IM = sys.argv[5].split(','); off2 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.; nr = int(sys.argv[7]) if len(sys.argv) > 7 else 1; hh = float(sys.argv[8]) if len(sys.argv) > 8 else 1.
s = own.draw(kd, j, seed, True); fr = any(iface.free(s)); bad, g = iface.check(s, np.linspace(0, s['travel'], 33) if not fr else (0.,))
if bad or min(g) < .009: out(name=s['name'], skip=str(bad), gap=min(g)); raise SystemExit
nb = iface.nbody(s); rc = np.array(measure.speeds(s, s['solids'])[:3*nb]).reshape(-1, 3); X, cell = iface.points(s)
for n in NS:
    dt = 1/n; N = min(max(int(round(s['travel']*n)), 4), 200); G = []
    for h, p, e, lay in ((.5, 4, .05, 4.), (.4, 5, .03, 3.))[:nr]:
        t = time.time(); G.append(ref.path(s, h, None, dt, N, None, p=p, eps=e, lay=lay)); print('# ref', n, N, 'sec %.0f' % (time.time()-t), flush=True)
    G0 = G[-1]['F']/rc; rm = np.sqrt((G0[2:]**2).sum(2).mean(0)); lst = .1*rm.max()
    if nr > 1: out(name=s['name'], n=n, imp='ref', kick=[measure.kick(G[0]['F'][:, b]/rc[b], G0[:, b], least=lst) for b in range(nb)])
    for im in IM:
        t = time.time(); pr.IMP = int(im)
        try:
            r = present.path(s, hh, np.array(s['off'])+off2, dt, N); F = r['F']/rc; K = [measure.kick(F[:, b], G0[:, b], least=lst) for b in range(nb)]; en = measure.energy(r, dt, s)
            np.savez(f"P_{s['name']}_{n}_{im}_{off2:g}_{hh:g}.npz", F=F, G=G0, t=r['t'], pose=r['pose'], pr=G[-1]['pose']); w = max(range(nb), key=lambda b: K[b]['top'])
            out(name=s['name'], n=n, imp=im, off=off2 if hh == 1 else 10*hh, steps=N, gap=min(g), rho=s['rho'], top=K[w]['top'], fifth=K[w]['fifth'], at=K[w]['at'], level=K[w]['level'], err=max(k['err'] for k in K), true=max(k['true'] for k in K), end=float(np.abs(r['pose'][-1]-G[-1]['pose'][-1]).max()), energy=en, warn=int(r['warn'].sum()), marks=r['marks'], cells=r['cells'], sec=time.time()-t)
        except Exception: out(name=s['name'], n=n, imp=im, bad=traceback.format_exc()[-500:])
