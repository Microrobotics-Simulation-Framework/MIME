"""scl.py CASE L: the second code: the unchanged solver and the one with everything stored once, side by side (--mode both), or the memory of one alone (--mode old, new). Numbers only."""
import sys, os, json, time, gc, resource, argparse, tracemalloc, numpy as np, scipy.sparse as sp
import cas, lp, truth, slots
from geom import Rig
from disc import Disc
from levels import Solver
from loop import Sys
nr = np.linalg.norm; ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('L', type=int); A('--mode', default='both'); A('--ctl', type=int, default=0); A('--ref', type=int, default=1); A('--reads', type=int, default=0); A('--form', default='long'); A('--jit', type=int, default=0); a = ap.parse_args()
t0 = time.time(); c = cas.case(a.case); L = a.L; os.makedirs('out', exist_ok=True); res = dict(case=a.case, L=L, mode=a.mode, form=a.form, room=c['inside'], code=2)
def save(st): res['stage'] = st; res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open('out/%s_L%d_%s_c2.json' % (a.case, L, a.mode), 'w'), default=lambda o: o.item()); print(st, '%.0f s %.2f' % (res['wall'], res['rss_gib']), flush=True)
def vm(): s = dict(l.split(':') for l in open('/proc/self/status') if l.startswith('Vm')); return int(s['VmRSS'].split()[0]) * 1024, int(s['VmHWM'].split()[0]) * 1024
def reset(): open('/proc/self/clear_refs', 'w').write('5')
class Walk:
    """bytes of arrays, and of other python objects, reachable and not seen before"""
    def __init__(s, skip=()): s.seen = set(map(id, skip)); s.keep = []
    def __call__(s, root):
        st = [root]; ar = ob = 0
        while st:
            o = st.pop()
            if isinstance(o, np.ndarray):
                while isinstance(o.base, np.ndarray): o = o.base
                if id(o) not in s.seen: s.seen.add(id(o)); s.keep.append(o); ar += o.nbytes
                continue
            if o is None or isinstance(o, (bool, int, float, str, type, np.generic)) or type(o).__name__ in ('module', 'function', 'method', 'builtin_function_or_method') or id(o) in s.seen: continue
            s.seen.add(id(o)); s.keep.append(o); ob += sys.getsizeof(o)
            if isinstance(o, dict): st += list(o.keys()) + list(o.values())
            elif isinstance(o, (list, tuple, set, frozenset)): st += list(o)
            elif hasattr(o, '__dict__'): st.append(vars(o))
            for t in type(o).__mro__: k = getattr(t, '__slots__', ()); st += [getattr(o, q, None) for q in ((k,) if isinstance(k, str) else k)]
        return ar, ob
def disc(): q = Disc(Rig(c['off'], c['d'], c['ecc'], 1., L, 3.)); return q
class Old:
    def __init__(s, sv): s.sv = sv; l = sv.lv[0]; s.D, s.Dt, s.cycle, s.tree, s.treeT = l.Dx, l.Dty, sv.cycle, sv.tree, sv.treeT
class New:
    def __init__(s, S): s.S = S; s.D, s.Dt, s.cycle, s.tree, s.treeT = S.Dx, S.Dty, S.cycle, S.tree, S.treeT
def data_new(S):
    class M:                                                  # the rows as the slot form holds them
        def __init__(s, f): s.f = f
        def __matmul__(s, x): return s.f(x)
    return lp.Data(S.F, S.G, S.D0, M(S.Bx), M(S.BTx), S.pj)
if a.mode != 'both':
    tracemalloc.start(); r0 = vm(); dc = disc(); dc.assemble(); gc.collect(); b0 = tracemalloc.get_traced_memory(); r1 = vm(); tracemalloc.reset_peak(); reset(); F, G, D0 = dc.F, dc.G, dc.D0
    if a.mode == 'old': sv = Solver(dc, lambda *q: None); S = Sys(sv); del dc; o, d = Old(sv), lp.Data(F, G, D0, S.B, S.BT, S.pj); root = [sv.lv, sv.patch, sv.P, sv.Tt, sv.R, sv.T0, S.BT]
    else: S = slots.Slots(dc, a.form); del dc; o, d = New(S), data_new(S); root = [S]
    x = tracemalloc.get_traced_memory(); r2 = vm(); gc.collect(); y = tracemalloc.get_traced_memory()[0]; tracemalloc.reset_peak(); reset(); r3 = vm()
    if a.mode == 'old': R, H = lp.loop(o, d)
    else: H = slots.cg(S, lean=True)[2]; f = lambda t: next((i for i, q in enumerate(H) if q['whole'] < t), None); R = dict(count8=f(1e-8), count10=f(1e-10), floor=min(q['whole'] for q in H))
    z = tracemalloc.get_traced_memory()[1]; r4 = vm(); res.update(run=R, traced=dict(system=b0[0], system_peak=b0[1], setup_peak=x[1], setup_left=y, loop_peak=z), rss=dict(before=r1[0], system_peak=r1[1], setup_peak=r2[1], after=r3[0], loop_peak=r4[1]), walk=Walk()(root), walk_all=Walk()([S, o, d])); save('done'); print(res); sys.exit()
dc = disc(); dc.assemble(); kd = np.sqrt(dc.diag)[:, None]; n = dc.n; sv = Solver(dc, lambda *q: None); Sy = Sys(sv); l = Sy.l; O = Old(sv); F, G, D0 = dc.F, dc.G, dc.D0; d = lp.Data(F, G, D0, Sy.B, Sy.BT, Sy.pj); pj = Sy.pj; res.update(n=n, leaves=len(dc.leaves), least_piece=float(min(x.vol / x.h**3 for x in dc.leaves)))
db = disc(); db.cf.update(dc.cf); db.assemble(); S = slots.Slots(db, a.form); del db; Q = New(S); dn = data_new(S); save('built')
theirs = [q for p in sv.patch[:-1] for q in p] + [sv.patch[-1][0]]; mine = [q[2] for v in S.lv for q in v.patches] + [S.last]; w = 0.
for t, m in zip(theirs, mine): R = m.full(); K = t[1] @ t[1].T; w = max(w, nr(R.T @ R - K) / nr(K))
res['stored'] = dict(patch_worst=w, cell_worst=max(nr((lambda T, X: T.T @ T - X.T @ X)(S.roots[i].full(), l.D[i][:, [list(l.cols[i]).index(s) for s in S.cols[i]]])) / nr(l.D[i].T @ l.D[i]) for i in range(S.nl)), wrong_places=abs(len(theirs) - len(mine))); save('stored'); print(res['stored'])
g = np.random.default_rng(77); en = lambda x: nr(O.D(x), axis=0); rel = lambda x, y: (en(x - y) / en(y)).tolist(); z = O.Dt(O.D(g.standard_normal((n, 3)) / kd)); res['cycle'] = {}
for nm, r in (('white', kd * g.standard_normal((n, 3))), ('loop', z - Sy.BT @ pj(O.treeT(z)))): x = O.cycle(r); y = Q.cycle(r); u = O.cycle(r * (1 + 2.2e-16 * g.choice([-1., 1.], r.shape))); res['cycle'][nm] = dict(diff=rel(y, x), floor=rel(u, x)); keepr, keepx, keepy = r, x, y
s_ = pj(g.standard_normal((len(dc.one), 3))); r = kd * g.standard_normal((n, 3)); res['cycle'].update(tree=rel(Q.tree(s_), O.tree(s_)), treeT=(nr(Q.treeT(r) - O.treeT(r), axis=0) / nr(O.treeT(r), axis=0)).tolist()); save('cycle'); print(res['cycle'])
w = Walk(); o_ = {k: sum(w(getattr(sv, k))) for k in ('lv', 'patch', 'P', 'Tt', 'R', 'T0')}; o_['BT'] = sum(w(Sy.BT)); res['bytes'] = dict(old=sum(o_.values()), old_parts=o_, new=sum(Walk()(S)), new_parts={k: sum(Walk()(v)) for k, v in vars(S).items()}, rows=0, blocks=5 * 6 * 8 * n)
from steps import ops
so = S.ops(); res['ops'] = [ops(Sy), so]; res['work'] = dict(old=ops(Sy)['step_one_column'], new=so['step_one_column'] if 'step_one_column' in so else so.get('step')); save('bytes'); print(res['bytes'], res['work'])
T = None
if a.ref:
    import corr; i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]); D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros(); del i, j
    T = truth.Truth(D, Sy.B, F, G, D0, dc.one); C = corr.Corr(T.D, T.B, l); res['ref'] = T.refine(C); res['drag'] = np.asarray(T.Es, float).tolist(); C.free(); del C; gc.collect(); save('reference'); print(res['ref'])
if a.ref and a.reads: Ro, Ho, res['reads'] = lp.reads(O, d, T)
else: Ro, Ho = lp.loop(O, d)
save('old loop'); H2 = slots.cg(S, lean=True)[2]; f = lambda t: next((i for i, q in enumerate(H2) if q['whole'] < t), None); Rn = dict(count8=f(1e-8), count10=f(1e-10), floor=min(q['whole'] for q in H2), whole=[q['whole'] for q in H2], rows=[q['rows'] for q in H2]); Hn = [dict(E=(q['E'] + q['E'].T) / 2) for q in H2]; Rm, Hm = lp.loop(Q, dn); res['old'], res['new'], res['new_my_loop'] = Ro, Rn, Rm; sz = nr(Ho[-1]['E']); res['drag_diff'] = [float(nr(x['E'] - y['E']) / sz) for x, y in zip(Ho, Hn)]
if T is not None: e = lambda H: [float(nr(np.asarray(x['E'] - T.Es, float)) / T.size) for x in H]; res['err_old'], res['err_new'] = e(Ho), e(Hn)
if T is not None:                                             # true rows (80 bits) and true field error, by step, both forms in the same loop; the end of the slot form's own loop
    Uf = np.asarray(T.U, float); uk = nr(O.D(Uf), axis=0); tr = lambda U: [float((nr(np.asarray(T.rows(U), float), axis=0) / d.ng).max()), float((nr(O.D(U - Uf), axis=0) / uk).max())]
    for nm, o, dd in (('old', O, d), ('new', Q, dn)): z = []; lp.loop(o, dd, keep=lambda k, U, p, m, E, w: z.append(tr(U))); res['true_' + nm] = z
    res['true_new_own'] = tr(slots.cg(S, lean=True)[0])
if a.jit:                                                 # the same rig, its loads off in the last bit
    res['jit'] = {}
    for nm, o in (('old', O), ('new', Q)):
        q = []
        for i in range(a.jit): h = np.random.default_rng(500 + i); D_ = lp.Data(F * (1 + 2.2e-16 * h.choice([-1., 1.], F.shape)), pj(G * (1 + 2.2e-16 * h.choice([-1., 1.], G.shape))), D0, Sy.B, Sy.BT, pj); r = lp.loop(o, D_)[0]; q.append([r['count8'], r['floor']])
        res['jit'][nm] = q
    print(res['jit'])
save('loops'); print(a.case, L, 'n', n, 'steps', Ro['count8'], Rn['count8'], Rm['count8'], Ro['count10'], Rn['count10'], 'floor %.1e %.1e' % (Ro['floor'], Rn['floor']), 'drag', res['drag_diff'][-1])
if a.ctl:
    used = np.bincount([k for v in S.lv for k in v.T.tolist()], minlength=len(S.roots)); ok = [k for k in np.flatnonzero(used > 1) if S.roots[k] is not None]; b0 = max(rel(keepy, keepx)); dr = max(res['drag_diff'][:4]); res['ctl_block'] = dict(base=b0, base_drag=dr, blocks=[])
    for e in g.choice(ok, 12, replace=False):
        k = S.roots[e].a.copy(); S.roots[e].a *= 1 + 1e-6; z = max(rel(Q.cycle(keepr), keepx)); _, h3 = lp.loop(Q, dn, 3); S.roots[e].a[...] = k; res['ctl_block']['blocks'].append([int(e), z, float(max(nr(x['E'] - y['E']) / sz for x, y in zip(h3, Ho)))])
    res['ctl_level'] = {}
    for K in (L, 1, 0): S.skip = K; r, _ = lp.loop(Q, dn); S.skip = None; res['ctl_level'][str(K)] = [r['count8'], r['floor']]
    print(res['ctl_block'], res['ctl_level'])
save('done')
