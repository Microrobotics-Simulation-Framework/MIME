"""drive.py MODE CASE L [CASE L ...] [--plant BYTES] [--form old|new|slots] [--ctl N]
twin: both forms in one process: stored blocks, one cycle, steps, drag, set-up time, controls.
scatter: the unchanged form alone, its drag by step (run it with other settings to see its own scatter).
traced / resident: bytes of one form alone in its process."""
import argparse, ctypes, gc, json, os, resource, sys, time, tracemalloc
import numpy as np
import scipy.sparse as sp

ap = argparse.ArgumentParser()
A = ap.add_argument
A('mode'), A('case'), A('L', type=int), A('--form', default='new'), A('--plant', type=float, default=0), A('--ctl', type=int, default=0), A('--same', type=int, default=0)
A('--settle', type=int, default=1), A('--tag', default='')
a = ap.parse_args()
t0, nr = time.time(), np.linalg.norm
os.makedirs('out', exist_ok=True)
rec = dict(mode=a.mode, case=a.case, L=a.L, form=a.form, tag=a.tag, plant=a.plant, settle=a.settle)


def save(st):
    rec['stage'], rec['wall'], rec['maxrss'] = st, time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    json.dump(rec, open('out/%s_%s_L%d_%s%s.json' % (a.mode, a.case, a.L, a.form, a.tag), 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(a.mode, a.case, a.L, a.form, st, round(rec['wall']), '%.2e' % rec['maxrss'], flush=True)


def vm():
    s = dict(l.split(':') for l in open('/proc/self/status') if l.startswith('Vm'))
    return int(s['VmRSS'].split()[0]) * 1024, int(s['VmHWM'].split()[0]) * 1024


def reset():
    open('/proc/self/clear_refs', 'w').write('5')


def walk(root, seen, hold, own=False):
    """bytes of arrays (own: of the views themselves, else of the buffers under them) and of other objects reachable from root and not seen before"""
    box, st = [0, 0], [root]
    while st:
        o = st.pop()
        if isinstance(o, np.ndarray):
            while not own and isinstance(o.base, np.ndarray):
                o = o.base
            if id(o) not in seen:
                seen.add(id(o)), hold.append(o)
                box[0] += o.nbytes
            continue
        if o is None or isinstance(o, (bool, str, int, float, type, np.generic)) or type(o).__name__ in ('module', 'function', 'method', 'builtin_function_or_method') or id(o) in seen:
            continue
        seen.add(id(o)), hold.append(o)
        box[1] += sys.getsizeof(o)
        if type(o).__name__ == 'SuperLU':                           # as it holds them: L and U, a number and a row index each
            box[0] += int(12 * o.nnz)
            continue
        if isinstance(o, dict):
            st += list(o.keys()) + list(o.values())
        elif isinstance(o, (list, tuple, set, frozenset)):
            st += list(o)
        else:
            if hasattr(o, '__dict__'):
                st.append(vars(o))
            for t in type(o).__mro__:
                sl = getattr(t, '__slots__', ())
                st += [getattr(o, k, None) for k in ((sl,) if isinstance(sl, str) else sl)]
    return box


def parts(S):
    seen, hold, o = set(), [], {}
    put = lambda k, *q: o.__setitem__(k, walk(list(q), seen, hold, True))
    put('leaf roots', S.roots[:S.nl]), put('merged roots', S.roots[S.nl:]), put('patch factors', [q[2] for v in S.lv for q in v.patches], S.last)
    put('transfers', [m[2] for v in S.lv for m in v.M]), put('transfers, other rows', [v.P2 for v in S.lv])
    put('rows', S.rowblk), put('function lists', S.cols), put('patch and level lists', [q[:2] for v in S.lv for q in v.patches], [(v.T, v.F, v.N, v.A2, v.J2, m[1]) for v in S.lv for m in v.M])
    put('graph factor', S.L, S.piv, S.perm, S.q, S.keep), put('graph own parts', S.lift, S.w, S.own), put('loads', S.F, S.G, S.D0, S.one), put('other', S)
    return o


if a.mode in ('traced', 'resident'):
    import cas, cells, old, slots
    from disc import Disc
    if a.settle:
        c = ctypes.CDLL('libc.so.6')
        rec['settle_ok'] = [c.mallopt(-3, 1 << 18), c.mallopt(-1, 1 << 18)]
    g = np.random.default_rng(0)                                    # library buffers in place before the base is read
    x = g.standard_normal((600, 90))
    np.linalg.qr(x), np.linalg.svd(x[:90]), x.T @ x
    del x
    gc.collect()
    rec['base'] = vm()[0]
    if a.mode == 'traced':
        tracemalloc.start()
    log = rec['log'] = []

    def hook(name):
        if a.mode == 'traced':
            y = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            log.append((name, y[0], y[1]))
        else:
            y = vm()
            reset()
            log.append((name, y[0], y[1]))
    keep = []

    def planted(name):
        if a.plant and name == 'graph':
            keep.append(np.ones(int(a.plant) // 8))
        hook(name)
    rig = cas.make(a.case, a.L)
    if a.mode == 'resident':
        reset()
    t = time.process_time()
    if a.form == 'new':
        S, run = cells.Cells(rig, planted), cells.loop
    elif a.form == 'old':
        S, run = old.Old(rig, hook), old.loop
    else:
        dc = Disc(rig)
        dc.assemble()
        hook('leaves')
        S = slots.Slots(dc, 'long')
        del dc

        def run(S):
            U, p, H = slots.cg(S, lean=True)
            return {}, H, U
    gc.collect()
    hook('set-up')
    rec['setup_cpu'] = time.process_time() - t
    r, H, U = run(S)
    hook('loop')
    rec.update(run=r, E=H[-1]['E'], n=S.n)
    if a.form != 'slots':
        rec['outside'] = 0 if a.form == 'new' else 12 * int(S.g.lu.nnz)     # the old arm's factor lives outside the tracer
    if a.form == 'new':
        rec['parts'] = parts(S)
    save('done')
    print([(k, '%.3g %.3g' % (x, y)) for k, x, y in log], rec.get('outside'), rec.get('parts'), r.get('count8'), rec['n'])
    sys.exit()

import cas, old
from levels import Mesh
t = time.process_time()
O = old.Old(cas.make(a.case, a.L))
rec['old_cpu'], rec['n'], rec['levels'] = time.process_time() - t, O.n, len(O.sv.lv)
if a.mode == 'scatter':
    r, H, U = old.loop(O)
    rec.update(run=r, E=[h['E'] for h in H])
    save('done')
    print(r['count8'], r['count10'])
    sys.exit()

import cells
snap = {}


def hook(name):
    if a.same and (name == 'graph' or name.startswith('merge')):
        S = hook.S
        K, cl, ids = S.at if name != 'graph' else (a.L, None, None)
        if cl is not None:
            snap[K] = (cl, ids, [S.loc[i].copy() for i in ids], [None if S.roots[i] is None else S.roots[i].full() for i in ids], [S.rowblk[i].copy() for i in ids])


class Spied(cells.Cells):
    def __init__(s, *q):
        hook.S = s
        super().__init__(*q)


t = time.process_time()
S = Spied(cas.make(a.case, a.L), hook)
rec['new_cpu'] = time.process_time() - t
rel = lambda x, y: float(nr(x - y) / nr(y))
rec['refactored'], rec['levels_new'] = S.refactored, S.stats
rec['same_n'] = S.n == O.n
l0 = O.sv.lv[0]
pat = [(q, m) for p, v in zip(O.sv.patch[:-1], S.lv) for q, m in zip(p, v.patches)] + [(O.sv.patch[-1][0], (S.last_slots, None, S.last))]
rec['patches'] = [sum(map(len, O.sv.patch[:-1])), sum(len(v.patches) for v in S.lv)]
st = dict(F=rel(S.F, O.F), G=rel(S.G, O.G), D0=rel(S.D0, O.D0), one=rel(S.one, O.one))
w = b = 0.0
for i in range(S.nl):
    D, c, o = S.roots[i].full(), S.cols[i], l0.cols[i]
    at = np.argsort(o)
    at = at[np.searchsorted(o, c, sorter=at)]
    X = l0.D[i][:, at]
    w = max(w, rel(D.T @ D, X.T @ X))
    b = max(b, rel(S.rowblk[i], O.B[4 * i:4 * i + 4][:, c].toarray()))
st['leaf_roots'], st['leaf_rows'] = w, b
if a.same:                                                          # every merged cell and transfer against the whole-level products
    from disc import Disc
    dc = Disc(cas.make(a.case, a.L))
    st['merged_roots'] = st['merged_rows'] = st['transfer'] = st['transfer_floor'] = 0.0
    fine = {j: j for j in range(O.n)}
    to_slot = np.arange(O.n)
    for lev, (K, (cl, ids, loc, roots, rows)) in enumerate(sorted(snap.items(), reverse=True)):
        l, P, v = O.sv.lv[lev + 1], O.sv.P[lev], S.lv[lev]
        assert l.K == K and l.cells == cl
        m = Mesh(dc, cl)
        assert 3 * m.n == l.n, 'dropped functions: compare by hand'
        new = np.full(l.n, -1)
        for e, (sh, ow) in enumerate(m.g):
            q = np.array([m.idx[kk] for kk in sorted({kk for x in sh for kk, _ in x}) + ow])
            old_no, slot = (q[:, None] * 3 + np.arange(3)).ravel(), (loc[e][:, None] * 3 + np.arange(3)).ravel()
            assert ((new[old_no] < 0) | (new[old_no] == slot)).all(), 'one function in two places'
            new[old_no] = slot
        assert len(np.unique(new)) == l.n
        for e, i in enumerate(ids):
            if i < S.nl:
                continue
            c = new[l.cols[e]]
            assert sorted(c) == sorted(S.cols[i])
            at = np.argsort(c)
            at = at[np.searchsorted(c, S.cols[i], sorter=at)]
            X = l.D[e][:, at]
            st['merged_roots'] = max(st['merged_roots'], rel(roots[e].T @ roots[e], X.T @ X))
            g = l.G[l.crow[e]][:, l.cols[e][at]].toarray()
            if len(g):
                st['merged_rows'] = max(st['merged_rows'], rel(rows[e], g))
        z = np.random.default_rng(3).standard_normal((l.n, 1))     # the whole transfer at once, in energy, beside its own floor (matrix by 80-bit data is not at hand: input off in the last bit)
        x = np.zeros((S.ns, 1))
        x[new] = z
        for i, C, B in v.M:
            x[C] = B @ x[S.cols[i]]
        x[v.A2] = v.P2 @ x[v.J2]
        fl, y = O.sv.lv[lev], P @ z
        y2 = P @ (z * (1 + 2.2e-16 * np.sign(np.random.default_rng(4).standard_normal(z.shape))))
        ef = lambda q: float(nr(fl.Dx(q)) / nr(fl.Dx(y)))
        st['transfer'], st['transfer_floor'] = max(st['transfer'], ef(x[to_slot] - y)), max(st['transfer_floor'], ef(y2 - y))
        to_slot = new
rec['stored'] = st
save('built')
print(st, rec['patches'], S.refactored, rec['old_cpu'], rec['new_cpu'])
g = np.random.default_rng(77)
en = lambda x: nr(O.Dx(x), axis=0)
kd = np.sqrt(O.diag)[:, None]
r = kd * g.standard_normal((O.n, 3))
x, y = O.cycle(r), S.cycle(r)
u = O.cycle(r * (1 + 2.2e-16 * g.choice([-1., 1.], r.shape)))
rec['cycle'] = dict(diff=en(x - y) / en(x), floor=en(u - x) / en(x))
rn = nr(r, axis=0)
rec['graph'] = dict(T=rel(S.T(O.G), O.T(O.G)), read=rel(O.BT @ O.pj(S.read(r)), O.BT @ O.pj(O.read(r))))
Ro, Ho, Uo = old.loop(O)
Rn, Hn, Un = cells.loop(S)
size = nr(Ho[-1]['E'])
dd = lambda p, q: [float(nr(i['E'] - j['E']) / size) for i, j in zip(p, q)]
rec.update(old=Ro, new=Rn, drag_diff=dd(Ho, Hn), field=float((en(Uo - Un) / en(Uo)).max()), E=[h['E'] for h in Ho], E_new=[h['E'] for h in Hn])
h = np.random.default_rng(5)                                        # the unchanged form, its loads off in the last bit
import lp
keep = O.data
O.data = lp.Data(O.F * (1 + 2.2e-16 * h.choice([-1., 1.], O.F.shape)), O.pj(O.G * (1 + 2.2e-16 * h.choice([-1., 1.], O.G.shape))), O.D0, O.B, O.BT, O.pj)
Rb, Hb, _ = old.loop(O)
O.data = keep
rec.update(bit=dict(count8=Rb['count8'], count10=Rb['count10']), bit_diff=dd(Ho, Hb))
save('loops')
k = Ro['count8']
print(k, Rn['count8'], Ro['count10'], Rn['count10'], 'drag', rec['drag_diff'][k if k is not None else -1], rec['bit_diff'][-1], rec['cycle'], rec['graph'], rec['field'])
if a.ctl:                                                           # one stored block changed by 1e-6: the first drags
    used = sorted({int(c) for v in S.lv for c in v.T})
    rec['ctl'] = []
    kinds = [('root', S.roots[int(i)]) for i in h.choice(used, a.ctl)] + [('patch', S.lv[j].patches[int(h.integers(len(S.lv[j].patches)))][2]) for j in h.integers(0, len(S.lv), a.ctl)]
    for nm, q in kinds:
        z = q.a.copy()
        q.a *= 1 + 1e-6
        _, H3, _ = cells.loop(S, 3)
        q.a[...] = z
        rec['ctl'].append((nm, max(dd(Ho, H3)), max(rec['drag_diff'][:4])))
    print(rec['ctl'])
save('done')
