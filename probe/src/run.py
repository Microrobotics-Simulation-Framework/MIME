"""python run.py SEED N Q [--unseen] [--r R] [--len L] [--gaps ..] [--count] [--h H]: one case, one record in out/."""
import argparse, json, os, resource, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('seed', type=int), ap.add_argument('n', type=int), ap.add_argument('q', type=float)
ap.add_argument('--unseen', action='store_true'), ap.add_argument('--count', action='store_true')
ap.add_argument('--r', type=float, default=0.16), ap.add_argument('--len', type=float, default=3.4)
ap.add_argument('--gaps', type=float, nargs='*'), ap.add_argument('--cap', type=int), ap.add_argument('--h', type=float, default=1.0)
ap.add_argument('--bq', type=float), ap.add_argument('--tag', default='')
a = ap.parse_args()
import place3
from scenes import scene
from union import URig, UDisc
from levels import Solver
from loop import Sys, block_cg, count

t0 = time.time()
kw = dict(r=a.r, length=a.len)
if a.gaps:
    kw['gaps'] = tuple((a.gaps * 6)[:6])
bodies, cav = scene(a.seed, a.n, **kw)
half = 8.0
org, n0 = np.array([-half] * 3), int(round(2 * half / a.h))
parts, owner = [b.parts[0] for b in bodies], list(range(len(bodies)))
S, info = place3.split_sets(parts, owner, cav, org, a.h, n0, a.q, seen=[0] if a.unseen else None, limit=a.cap, bq=a.bq)
rec = dict(seed=a.seed, n=a.n, q=a.q, unseen=a.unseen, r=a.r, length=a.len, gaps=a.gaps, cap=a.cap, bq=a.bq, h=a.h, levels=len(S), place=info)
wet = []
for k, C in enumerate(place3.leaves(S, n0)):
    X = org + a.h / 2**k * (C + 0.5)
    e = a.h / 2**k * 0.866
    ok = cav.dist(X)[0] < e
    for p in parts:
        ok &= p.dist(X)[0] > -e
    wet.append(int(ok.sum()))
rec['leaves_counted'] = wet
os.makedirs('out', exist_ok=True)
name = 'out/s%d_n%d_q%g%s%s.json' % (a.seed, a.n, a.q, '_unseen' if a.unseen else '', ('_b%g' % a.bq if a.bq else '') + ('_r%g' % a.r if a.r != 0.16 else '') + a.tag)


def write():
    rec.update(seconds=time.time() - t0, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    json.dump(rec, open(name, 'w'), default=lambda o: o.item() if hasattr(o, 'item') else o.tolist())


write()
print('counted', sum(wet), wet, flush=True)
if a.count:
    raise SystemExit
rig = URig(bodies, cav, S, a.h, half)
npts = [0]
f0 = rig.fields


def fields(X):
    npts[0] += len(X)
    return f0(X)


rig.fields = fields
dc = UDisc(rig)
rec['t_leaves'] = time.time() - t0
print('leaves', len(dc.leaves), '%.0f s' % rec['t_leaves'], flush=True)
dc.assemble()
sh = np.array([l.vol / l.h**3 for l in dc.leaves])
hold = [len([i for i in l.touch if i < len(parts)]) for l in dc.leaves]
rec.update(unknowns=dc.n, leaves=len(dc.leaves), by_level=[sum(l.k == k for l in dc.leaves) for k in range(rig.L + 1)], closure=dc.closure, stat={k: int(v) for k, v in rig.stat.items()},
           points=npts[0], wall_work=npts[0] * len(rig.surf), least_share=float(sh.min()), touch=[sum(i in l.touch for l in dc.leaves) for i in range(len(parts))],
           most_walls=max(hold), several=sum(x > 1 for x in hold), t_assembled=time.time() - t0)
print('assembled', dc.n, 'closure %.1e' % dc.closure, rec['stat'], '%.0f s' % rec['t_assembled'], flush=True)
write()
rig.faces.clear()
sv = Solver(dc, log=lambda *x: None)
rec['bytes'] = sv.bytes()
seen_, rb = set(), 0
for l in sv.lv:
    for d in l.D:
        rb += 0 if id(d) in seen_ else d.nbytes
        seen_.add(id(d))
rec['roots_once'] = rb
rec['dropped'] = [s.get('dropped') for s in sv.stats if 'dropped' in s]
rec['short'] = [s.get('short') for s in sv.stats if 'short' in s]
rec['least_row_sv'] = min([s['least_row_sv'] for s in sv.stats if 'least_row_sv' in s] + [1.0])
dc.B = None
dc.cf.clear()
dc.boxes.clear()
print('solver %.0f s, peak so far %.2f GB' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9), flush=True)
Sy = Sys(sv)
U, p, H = block_cg(Sy, dc.F, dc.G, limit=60, keep=False)
DU, x = Sy.l.Dx(U), dc.F.T @ U
R = dc.D0 - x - x.T + DU.T @ DU
R2 = dc.D0 - x - dc.G.T @ p
rec.update(R=R.tolist(), passes=count(H, 'whole', 1e-8), whole=[h['whole'] for h in H], rows=H[-1]['rows'], asym=float(np.linalg.norm(R - R.T) / np.linalg.norm(R)),
           reaction=float(np.linalg.norm(R2 - R) / np.linalg.norm(R)), least=float(np.linalg.eigvalsh(R + R.T)[0] / 2))
write()
print('passes', rec['passes'], 'whole %.1e' % H[-1]['whole'], 'rows %.1e' % H[-1]['rows'], 'drag', np.diag(R)[:3], '%.0f s' % rec['seconds'], 'peak %.2f GB' % (rec['peak'] / 1e9), flush=True)
