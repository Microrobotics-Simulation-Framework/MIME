"""walk.py POSE ECC OUT [h L m]: every byte alive while the loop runs, by kind, found by walking the live objects (each buffer once), at the second call of the cycle."""
import json, resource, sys
import numpy as np
import scipy.sparse as sp
from geom import Rig, pose
from disc import Disc
from levels import Solver
from loop import Sys, block_cg
from run import write

a = sys.argv
h, L, m = (float(a[4]), int(a[5]), float(a[6])) if len(a) > 4 else (1.0, 3, 3.0)
dc = Disc(Rig(*pose(int(a[1])), float(a[2]), h, L, m))
dc.assemble()
sv = Solver(dc, lambda *a: None)
S = Sys(sv)
seen, hold = set(), []


def walk(o, box):
    """adds array buffers to box[0], python containers and numbers to box[1]"""
    if isinstance(o, np.ndarray):
        while isinstance(o.base, np.ndarray):
            o = o.base
        if id(o) not in seen:
            seen.add(id(o)), hold.append(o)
            box[0] += o.nbytes
            if o.dtype == object:
                for x in o.ravel():
                    walk(x, box)
        return
    if o is None or isinstance(o, (bool, type, str)) or callable(o) and not hasattr(o, 'data') or type(o).__name__ == 'module' or id(o) in seen:
        return
    seen.add(id(o)), hold.append(o)
    box[1] += sys.getsizeof(o)
    if sp.issparse(o):
        for q in ('data', 'indices', 'indptr'):
            walk(getattr(o, q), box)
    elif isinstance(o, dict):
        for k, v in o.items():
            walk(k, box), walk(v, box)
    elif isinstance(o, (list, tuple, set, frozenset)):
        for v in o:
            walk(v, box)
    elif hasattr(o, '__dict__'):
        for v in vars(o).values():
            walk(v, box)


kinds = {}


def put(kind, *os):
    b = kinds.setdefault(kind, [0, 0])
    for o in os:
        walk(o, b)


calls = [0]
frozen = sv.cycle


def spy(b, i=0):
    if i == 0:
        calls[0] += 1
        if calls[0] == 2:
            f = dict(sys._getframe(1).f_locals)
            f.pop('H', None), f.pop('S', None), f.pop('sv', None), f.pop('log', None)
            l0 = sv.lv[0]
            put('system: leaf energy rows', l0.D), put('system: leaf index lists', l0.cols), put('system: leaf rows', l0.G)
            put('system: loads', dc.F, dc.G, dc.D0, dc.one, dc.diag)
            for l in sv.lv[1:]:
                put('coarser levels: energy rows', l.D), put('coarser levels: index lists', l.cols), put('coarser levels: row matrices', l.G)
            for q in sv.patch:
                for C, Y, parts in q:
                    put('patches: kernel blocks', Y), put('patches: index lists', C, parts)
            put('transfers', sv.P), put('tree: restoring maps', sv.Tt, sv.T0), put('tree: closing sums', sv.R)
            put('second copy of the leaf rows (transposed)', S.BT)
            put('residual report: absolute values', S.aD, S.aB, S.aBT)
            for k, v in f.items():
                put('loop blocks', v)
                names.append((k, list(v.shape)) if isinstance(v, np.ndarray) else (k,))
            put('left over from the set-up, not used by the loop: levels', sv.lv, sv.E, getattr(sv, 'Emesh', None), sv.tlast, sv.stats)
            put('left over from the set-up, not used by the loop: discretisation', dc)
            put('left over: rest', sv, S)
    return frozen(b, i)


names = []
sv.cycle = spy
block_cg(S, dc.F, dc.G, limit=2, keep=False)
c = 8 * 6
cyc = sum(c * (l.n + int(l.off[-1])) for l in sv.lv[:-1]) + sum(c * l.n for l in sv.lv[1:]) * 2       # x and y a level; the residual handed down and the correction handed up
n = dc.n
rec = dict(pose=int(a[1]), ecc=float(a[2]), h=h, unknowns=n, rows=4 * len(dc.leaves), vector_bytes=8 * n, kinds={k: dict(arrays=v[0], python_objects=v[1]) for k, v in kinds.items()}, inside_one_cycle_counted=cyc, loop_locals=names)
g = lambda w: sum(v[0] for k, v in kinds.items() if w(k))
rec['method_arrays'] = g(lambda k: not k.startswith(('system', 'residual', 'left over')))
rec['system_arrays'] = g(lambda k: k.startswith('system'))
rec['report_arrays'] = g(lambda k: k.startswith('residual'))
rec['left_over_arrays'] = g(lambda k: k.startswith('left over'))
rec['method_in_vectors'] = rec['method_arrays'] / (8 * n)
rec['check_against_formula'] = sv.bytes()
rec['levels'] = [dict(level=l.K, energy_rows=sum(d.nbytes for d in l.D), index_lists=sum(q.nbytes for q in l.cols), rows=int(l.G.data.nbytes + l.G.indices.nbytes + l.G.indptr.nbytes), kernel_blocks=sum(Y.nbytes for _, Y, _ in q)) for l, q in zip(sv.lv, sv.patch)]
rec['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
write(rec, a[3])
print(json.dumps({k: v for k, v in rec.items() if k not in ('loop_locals', 'levels')}, indent=0, default=lambda o: o.item()))
