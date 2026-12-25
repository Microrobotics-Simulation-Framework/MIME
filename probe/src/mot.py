"""python -B mot.py OUT.jsonl [n=6] [seed=3] [dt=.05] [t0=0] [steps=0] [rho=1] [scale=4] [h=1] [pc=0] [ng=8] [arm=B0] [blind=0]
a disc of radius 1 on a given path x(t) = -A cos(pi t), 0 < t < 1, among fixed thin discs in a square box 8 x 8; every step's force, passes, pieces born and gone, volume rows"""
import os, sys, json, time
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np, cases25 as C, motion, model as M, space as Sp, geo as G, place as Pl, soft, field as FL
KW = {k: v for k, v in (a.split('=') for a in sys.argv[2:])}; own = dict(n=6, seed=3, dt=.05, t0=0., steps=0, A=.4, pc=0, blind=0, rho=1., tr=1, pose=0, secs=3000.)
for k in own: own[k] = type(own[k])(float(KW.pop(k))) if k in KW else own[k]
arm = KW.pop('arm', 'B0'); opt = dict(rho=6.4, K_max=14, ng=8); drho = own['rho']; [opt.__setitem__(k, float(v)) for k, v in KW.items()]
Sp.PIECE = own['pc']; S = FL.field(own['seed'], own['n']); POSE = [(.21, .37, .3), (.702832, .617203, .846583)][own['pose']]
class Mov(motion.Moving):
    def __init__(s, *a): super().__init__(*a); s.fx = [G.turn(q, s.f.a, s.f.o) for d in S for z in [C.disc(d[:2], d[2])] for q in G.pieces(z)]
    def geom(s, body=None, box=None):
        cur = [(q, 0) for q in (body or s.body)[0]['curves']]; ow = [np.zeros(len(q), int) for q, _ in cur]
        for q in s.fx: cur.append((q, 1)); ow.append(np.full(len(q), s.nr))
        for q, v in box or s.box: cur.append((q, -2)); ow.append(np.full(len(q), s.nr))
        g = Sp.Geom(cur, ow, s.nr + 1); g.bodyof = np.array([0, 1]); return g
    def cells(s, body=None, box=None, ext=None):
        o = s.opt; P = list((body or s.body)[0]['curves']); ow = [1] * sum(map(len, P)); q = o['scale']
        if not own['blind']:
            for i, z in enumerate(s.fx): P.append(z); ow += [2 + i] * len(z)
        for z, v in box or s.box: P.append(z); ow += [0] * len(z)
        w = Pl.Wanted(np.concatenate(P), np.array(ow), o['h'], int(o['K_max']), rho=o['rho'] / q, gamma=o['gamma'] / q, kappa=o['kappa'] / q, beta=o['beta'] * q); lo, hi = ext or (s.lo, s.hi); i0 = np.floor(lo / o['h']).astype(int) - 1; i1 = np.ceil(hi / o['h']).astype(int) + 1; c = w.cells(i0, *i1 - i0); s.stop = w.stop; return c
motion.Moving = Mov; _imp = motion.implicit; LOG = []; last = {}
def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    a, p, z = _imp(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0, old); q, inv, _, nr = o.r; w = o.W[q]; A = np.bincount(inv, w, nr); cell = np.empty(nr, np.int64); cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]; H = o.t.h / 2. ** o.t.lev[cell]
    P = {(int(l), int(i), int(j)): float(x / y ** 2) for l, (i, j), x, y in zip(o.t.lev[cell], o.t.ij[cell], A, H)}; v = (z['B'] @ a - b).reshape(-1, 3); row = dict(it=z['iters'], ok=z['ok'], least=z['least'], n=z['n'], np=len(P), small=min(P.values()), vol=float(abs(v[:, 0]).max()), N=len(o.W), area=float(A.sum()))
    if last: row['born'] = [[*k, P[k]] for k in P if k not in last['P']][:60]; row['nborn'] = sum(k not in last['P'] for k in P); row['ngone'] = sum(k not in P for k in last['P'])
    last['P'] = P; LOG.append(row); return a, p, z
motion.implicit = implicit; pi = np.pi; A = own['A']
def path(t): t = t + own['t0']; return np.array([-A * np.cos(pi * t), 0.]), 0., np.array([A * pi * np.sin(pi * t), 0.]), 0.
if __name__ == '__main__':
    n = own['steps'] or round((1 - own['t0']) / own['dt']); z = path(0.); c = dict(letter='m', eq='ns', rho=drho, box=C.box(-4, 4, -4, 4), bodies=[C.rigid(C.disc(tuple(z[0]), 1.))], pose=path, T=1., dt=own['dt'], motions={}); t = time.time()
    r = motion.run(c, POSE, dt=own['dt'], steps=n, arm=arm, transport=own['tr'], budget=own['secs'], **opt)[0]
    d = dict(own=own, arm=arm, opt=opt, S=S, t=[own['t0'] + x for x in r['t']], F=r['F'], T=r['T'], E=r['E'], ok=r['stop_reached'], tres=r['transport_residual'], tE=r['transport_energy'], lev=[r['levels_least'], r['levels']], GB=r['peak_GB'], wall=round(time.time() - t), log=LOG)
    open(sys.argv[1], 'a').write(json.dumps(d) + '\n'); print(own, opt, len(r['F']), 'steps ok', r['stop_reached'], d['wall'], 's', d['GB'], 'GB', 'F', np.round(r['F'], 4).tolist()[:3], 'n', LOG[-1]['n'], 'vol', max(x['vol'] for x in LOG), 'tres', d['tres'], d['lev'])
