"""python -B isol.py OUT.json POSE RULE DT N : one prescribed motion from rest at a given lattice pose; RULE old, loose, K, Kloose (volume rule by halving, tight or loose numbers; K: a weight a level) or pieceNG (by piece, order NG)"""
import sys, json, time, numpy as np, cases25 as C, motion, space as Sp, soft
out, p, rule, dt, n = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
P = dict(r9=(0.6713797654519903, 0.31460862958602454, 0.6983416782426328), r3=(0.9821178891511857, 0.10554536409169823, 0.37986791454038715), r12=(0.06041400683538589, 0.8222768260012443, 0.6045799778388115), r5=(0.20296694484193956, 0.13858130234664234, 1.3918119593032456))
opt = {}; arm = 'K' if rule[0] == 'K' else 'N0'
if rule.endswith('loose'): opt = dict(motion.LOOSE)
if rule.startswith('piece'): Sp.PIECE = 2; Sp.FACE = 1; opt = dict(ng=float(rule[5:]), direct=1.)
LOG = []; last = {}; _imp = motion.implicit
def pieces(o, lab):
    """area over the cell's of the fluid pieces that carry rows"""
    q, inv, _, nr = o.r; w = o.W[q]; A = np.bincount(inv, w, nr); cell = np.empty(nr, np.int64); cell[inv] = o.gl[np.repeat(np.arange(len(o.gl)), np.diff(o.gp))[q]]; H_ = o.t.h / 2. ** o.t.lev[cell]
    return {(int(l), int(i), int(j)): float(a / b ** 2) for l, (i, j), a, b in zip(o.t.lev[cell], o.t.ij[cell], A, H_)}
def implicit(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0=None, old=None):
    r = _imp(o, cm, C_, inside, MU, lab, comp, f, b, a0, fr, opt_, p0, old); Q = pieces(o, lab)
    LOG.append(dict(new=[[*k, Q[k]] for k in Q if last and k not in last['Q']], gone=[[*k, last['Q'][k]] for k in last.get('Q', {}) if k not in Q], least=min(Q.values()))); last['Q'] = Q; return r
motion.implicit = implicit; t = time.time()
r = motion.run(dict(C.CASES['S6b.N1']), P[p], dt=dt, steps=n, arm=arm, **opt)[0]
json.dump(dict(pose=p, rule=rule, dt=dt, t=list(r['t']), F=r['F'], T=r['T'], log=LOG, ok=r['stop_reached']), open(out, 'w')); print(out, len(r['F']), r['stop_reached'], round(time.time() - t), 's', r['peak_GB'], 'GB')
