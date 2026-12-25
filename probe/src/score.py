"""From run files (run.py) to one line a run and tables a group. python score.py SEED|open REFMODULE FILES.. > lines.json   (reference files of two sizes among them)
The scorer runs it; the definitions are measure.py's. Prints JSON lines, then tables as text on stderr."""
import sys, json, gzip, glob, collections, numpy as np
import measure as m
from run import pick
from gen import first
from iface import placed, points, nbody, pose, free
L = m.LINE


def load(files): return [json.load(gzip.open(f, 'rt')) for f in files]
def reach(sc): return np.array(m.speeds(sc, sc['solids'])[2:3*nbody(sc):3])


def rest(sc, r, ref, own):
    """r run, ref reference (finer), own reference (coarser)"""
    X, c = points(sc); nx = len(X); us = lambda z: np.asarray(z['u'], float)[:, :nx]; cu = lambda z: m.through(sc, np.asarray(z['u'], float)[:, nx:], z['R']); s = m.speeds(sc, sc['solids']); a, b = r['out'], ref['out']; o = dict(force=m.force(a['R'], b['R'])[0], where=m.force(a['R'], b['R'])[1], joint=m.joint(a['R'], b['R'], nbody(sc)), **m.speed(us(a), us(b), c, s), cut=cu(a)); p = own['out']
    o['ref'] = dict(force=m.force(p['R'], b['R'])[0], joint=m.joint(p['R'], b['R'], nbody(sc)), **m.speed(us(p), us(b), c, s), cut=cu(b), leak=b.get('leak'), miss=b.get('miss'))
    if 'unknowns' in a:
        n = nbody(sc)*3; R = np.array(a['R']); d = np.sqrt(np.diag(R)); o.update(vol=float(np.max(np.abs(a['vol']))), ends=float(np.abs(R[n:].sum(0)/np.maximum(np.abs(R[n:]).max(0), 1e-3)).max()) if len(R) > n else 0., warn=bool(a['warn']), iters=a['iters'], unknowns=a['unknowns'], cells=a['cells'], hmin=a['hmin'], points=a['points'], **m.sizes(a))
        o['over'] = [k for k, z in (('force', o['force'] > L['force']), ('cell', o['cell'] > L['speed']), ('vol', o['vol'] > L['vol']), ('ends', o['ends'] > L['vol'])) if z]
        o['over2'] = [k for k, z in (('probe', o['probe'] > L['probe'] and o['ref']['probe'] <= L['probe']/10), ('joint', max(map(abs, o['joint'])) > L['joint'] and max(map(abs, o['ref']['joint'])) <= L['joint']/10), ('cut', o['cut'] > L['cut'])) if z]
        o['undecided'] = [k for k, l in (('force', L['force']), ('cell', L['speed'])) if o['ref'][k] > l/10]
    return o


def path(sc, rs, refs, own):
    """rs: the parts of one run in order; refs the reference's at the same steps; own: the reference's second size"""
    rh = reach(sc); o = dict(parts=len(rs)); K = []; J = []; E = []
    def body(z): F = np.array(z['out']['F'], float); F[..., 2] /= rh; return F
    for r, g, w in zip(rs, refs, own):
        A, B, C = body(r), body(g), body(w); f = .1*max(np.sqrt((B[2:, k]**2).sum(1).mean()) for k in range(B.shape[1])); K.append(max((m.kick(A[:, k], B[:, k], least=f) for k in range(A.shape[1])), key=lambda q: q['top'])); z = [m.kick(C[:, k], B[:, k], least=f) for k in range(A.shape[1])]; J.append(max(q['top'] for q in z)); E.append(max(q['err'] for q in z))
    o.update(max(K, key=lambda q: q['top']), err=max(k['err'] for k in K), refkick=max(J), referr=max(E))
    a = [r['out'] for r in rs]; dt = rs[0]['dt']; e = [m.energy(z, dt, sc) for z in a]; o.update(gap=max(z['gap'] for z in e), rises=sum(z['rises'] for z in e), vol=float(max(np.max(np.abs(z['vol'])) for z in a)), warn=float(np.mean(np.concatenate([np.atleast_1d(z['warn']) for z in a]))), new=int(sum(np.sum(z['new']) for z in a)), iters=a[0]['iters'], unknowns=a[0]['unknowns'], cells=a[0]['cells'], **m.sizes(a[0]))
    v = [np.nanmax(np.hypot(*np.moveaxis(np.array(z['out']['u'], float)-np.array(g['out']['u'], float), -1, 0)))/max(np.nanmax(np.hypot(*np.moveaxis(np.array(g['out']['u'], float), -1, 0))), 1.) if np.size(z['out']['u']) else 0. for z, g in zip(rs, refs)]; o['probe'] = float(max(v))
    e = [np.array(z['out']['Q'], float) for z in rs]; g = [np.array(z['out']['Q'], float) for z in refs]; o['endflow'] = max(float(np.sqrt(((x-y)[2:]**2).mean(0)).max()/max(np.sqrt((y[2:]**2).mean(0)).max(), .1)) for x, y in zip(e, g)) if e[0].size else 0.
    if any(free(sc)): P = np.array(a[-1]['pose'])[-1, :, :2]-np.array(refs[-1]['out']['pose'])[-1, :, :2]; o['endplace'] = float(np.hypot(*P.T).max()/max(np.hypot(*np.array(refs[-1]['out']['pose'])[-1, :, :2].T).max(), 1e-9))
    o['over'] = [k for k, z in (('force', o['err'] > .05), ('vol', o['vol'] > L['vol']), ('energy', o['gap'] > L['energy'] or o['rises'] > 0), ('points', o['probe'] > L['probe']), ('end place', o.get('endplace', 0) > .05), ('end flow', o['endflow'] > .05)) if z]; o['undecided'] = [k for k, z in (('force', o['referr'] > .005),) if z]
    return o


def main(seed, refmod, files):
    D = load(files); S = {s['name']: s for mv in (False, True) for s in pick(seed, 'all', mv)}; lines = []; R = collections.defaultdict(list)
    for d in D:
        if d['code'] == refmod and 'out' in d: R[d['kind'], d['scene'], d['lev'], d['part'][1]].append(d)
    runs = collections.defaultdict(list)
    for d in D:
        if d['code'] != refmod: runs[d['code'], d['kind'], d['scene'], d['place'], d['h'], d['lev'], d['part'][1]].append(d)
    for (code, kind, name, pl, h, lev, np_), rs in sorted(runs.items()):
        sc = S[name]; q = dict(code=code, kind=kind, scene=name, group=sc['group'], place=pl, h=h, lev=lev, sec=sum(r['sec'] for r in rs)); rs.sort(key=lambda r: r['part'][0]); bad = [r.get('refused') and 'refused: '+r['refused'] or r.get('error') and 'error: '+r['error'][-160:] or r['bad'] and 'shape: %s' % r['bad'] for r in rs]; bad = [b for b in bad if b]
        g = []
        for k in range(1, np_+1): g += sorted({r['h']: r for r in R[kind, name, lev, np_] if r['part'][0] == k and (r['out'].get('leak') or 0) <= 1e-6}.values(), key=lambda r: r['h'])[:2]          # the two finest
        if bad or len(rs) != np_: q['loud'] = bad[0] if bad else 'parts missing'
        elif len(g) < 2*np_: q['noref'] = 1
        else:
            try: q.update(rest(sc, rs[0], g[0], g[1]) if kind == 'rest' else path(sc, rs, g[::2], g[1::2]))
            except Exception as e: q['fail'] = repr(e)[:200]
        lines.append(q); print(json.dumps(m_plain(q)))
    return lines


def m_plain(x):
    if isinstance(x, dict): return {k: m_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [m_plain(v) for v in x]
    if isinstance(x, (np.ndarray, np.generic)): return m_plain(x.tolist())
    return float('%.4g' % x) if isinstance(x, float) else x


def tables(T, out=sys.stderr):
    p = lambda *a: print(*a, file=out); med = lambda z: float(np.median(z)) if len(z) else float('nan'); dead = lambda q: 'loud' in q or 'fail' in q; F = [q for q in T if first(q['scene'])]; k95 = lambda k, n: '%d of %d [%.0f..%.0f %%]' % (k, n, *(100*z for z in m.rate95(k, n))) if n else '0 of 0'
    p('\nREST. miss: over the force or speed line, or loud. k of n [95 %% range of the true rate]. held1: at most n // 12 misses (none under 12); held2: and no silent error over 20 %%'.replace('%%', '%'))
    p('own columns (not in held): asked points over 10 %, joint motions over 10 %, flow through a cut over 1 %; silent = over the line without a mark')
    for key in sorted({(q['code'], q['place'], -q['h'], g) for q in T if q['kind'] == 'rest' for g in (q['group'], '~ all')}):
        Z = [q for q in T if q['kind'] == 'rest' and (q['code'], q['place'], -q['h']) == key[:3] and key[3] in (q['group'], '~ all')]; G = [q for q in Z if 'force' in q and not q['undecided']]; lo = [q for q in Z if dead(q)]; n = len(G)+len(lo)
        if not n: p('%-8s %-4s %-5g %-8s %d scenes: none scored' % (key[0], key[1], -key[2], key[3], len(Z))); continue
        M = [q for q in G if q['over']]; mi = [q for q in G if 'force' in q['over'] or 'cell' in q['over']]; k = len(mi)+len(lo); si = [q for q in M if not q['warn']]; ws = max([max(q['force'], q['cell']) for q in si], default=0); h1 = k <= n//12; ok = [q for q in G if not q['over']]
        p('%-8s %-4s %-5g %-8s miss %s (force %d, speed %d, loud %d); held1 %s held2 %s; not decided %d, no reference %d' % (key[0], key[1], -key[2], key[3], k95(k, n), sum('force' in q['over'] for q in G), sum('cell' in q['over'] for q in G), len(lo), h1, h1 and ws <= .2, sum(bool(q.get('undecided')) for q in Z), sum('noref' in q for q in Z)))
        if G: p('%27s force %.2f (%.1f)  speed %.2f (%.1f) %% | silent: lines %d, worst %.0f %%; points %d; joint %d; cut %d (worst %.1e) | marked: %s of the misses, %s of the good' % ('', 100*med([q['force'] for q in G]), 100*max(q['force'] for q in G), 100*med([q['cell'] for q in G]), 100*max(q['cell'] for q in G), len(si), 100*ws, *(sum(o in q['over2'] and not q['warn'] for q in G) for o in ('probe', 'joint', 'cut')), max(q['cut'] for q in G), k95(sum(q['warn'] for q in M), len(M)), k95(sum(q['warn'] for q in ok), len(ok))))
    p('\nPAIRED (main reading): median of error A / error B over the scenes both answered [95 %% range]; errors under the reference\'s own count as that; n, and scenes one of them did not answer'.replace('%%', '%'))
    for kind, names in (('rest', ('force', 'cell', 'probe')), ('path', ('top', 'err', 'endflow'))):
        for pl, h, lev in sorted({(q['place'], -q['h'], q['lev']) for q in T if q['kind'] == kind}):
            Q = collections.defaultdict(dict)
            for q in T:
                if q['kind'] == kind and (q['place'], -q['h'], q['lev']) == (pl, h, lev): Q[q['code']][q['scene']] = q
            C = sorted(Q)
            for a, b in ((a, b) for i, a in enumerate(C) for b in C[i+1:]):
                for g in ['~ all']+sorted({q['group'] for q in Q[a].values()}):
                    N = [n for n in set(Q[a]) & set(Q[b]) if g in ('~ all', Q[a][n]['group'])]; r = []
                    for w in names:
                        f = lambda z: z['ref'][w] if kind == 'rest' else z['refkick'] if w == 'top' else z['referr'] if w == 'err' else 0.
                        B = [n for n in sorted(N) if w in Q[a][n] and w in Q[b][n] and max(Q[a][n][w], Q[b][n][w]) > 0]
                        if len(B) > 2: r.append('%s %.2f [%.2f, %.2f] n %d' % (w, *m.ratio([Q[a][n][w] for n in B], [Q[b][n][w] for n in B], [f(Q[a][n]) for n in B]), len(B)))
                    p('%s %s h %g level %d %-8s %s / %s: %s; one loud %d' % (kind, pl, -h, lev, g, a, b, '; '.join(r) or 'fewer than three', sum(dead(Q[a][n]) or dead(Q[b][n]) for n in N)))
    p('\nPATHS: code h scene: kick at the time steps, verdict (slope), reference kick, true step, force error, end flow error, energy rises, volume, share of steps marked, lines crossed at the finest step (SILENT if never marked)')
    H = collections.defaultdict(list)
    for key in sorted({(q['code'], q['place'], -q['h'], q['scene']) for q in T if q['kind'] == 'path'}):
        A = sorted([q for q in T if q['kind'] == 'path' and (q['code'], q['place'], -q['h'], q['scene']) == key], key=lambda q: q['lev']); Z = [q for q in A if 'top' in q]; tag = '%-8s %-4s %-5g %s:' % (key[0], key[1], -key[2], key[3])
        if any(dead(q) for q in A): p(tag, 'loud at level', [q['lev'] for q in A if dead(q)], [q.get('loud') or q.get('fail') for q in A if dead(q)][0]); H[key[:3]].append((1, 0, 1))
        if len(Z) < 2:
            p(tag, 'fewer than two time steps'); continue
        v, s = m.verdict([q['top'] for q in Z], [4.**-q['lev'] if Z[0]['group'] != 'long' else 2.**-q['lev'] for q in Z], floor=Z[-1]['refkick']); z = Z[-1]; ov = list(z['over'])+([v] if v in ('stays', 'grows') else []); si = bool(ov) and z['warn'] == 0
        if not any(dead(q) for q in A): H[key[:3]].append((bool(ov), si, 0))
        p(tag, ' '.join('%.4f' % q['top'] for q in Z), v, '(%.2f)' % s, 'ref %.4f' % z['refkick'], 'true %.3f' % z['true'], 'err %.3f' % z['err'], 'ends %.3f' % z['endflow'], 'rises %d' % sum(q['rises'] for q in Z), 'vol %.1e' % max(q['vol'] for q in Z), 'marked %.2f' % z['warn'], 'end place %.3f' % z['endplace'] if 'endplace' in z else '', 'over: '+', '.join(ov) if ov else '', 'SILENT' if si else '', 'not decided: '+', '.join(z['undecided']) if z['undecided'] else '')
    for key, v in H.items(): p('paths %s %s h %g: over a line or loud %s, silent %d, loud %d. By group: seen in k of n only, no verdict' % (key[0], key[1], -key[2], k95(sum(q[0] for q in v), len(v)), sum(q[1] for q in v), sum(q[2] for q in v)))
    p('\nBUDGETS (first set, scenes run at three sizes or more): error (larger of force and speed, %) of each code at three budgets. store_apply: to apply the equations; store_direct, work_direct: + common factor; store, work: own solver. Runs finer than a loud one are left out')
    S = collections.defaultdict(lambda: [0, 0, 0])
    for nm in sorted({q['scene'] for q in F if q['kind'] == 'rest'}):
        A = [q for q in F if q['kind'] == 'rest' and q['scene'] == nm and q['place'] == 'off']; L_ = {c: sorted([q['h'] for q in A if q['code'] == c and dead(q)]) for c in {q['code'] for q in A}}
        for c, hs in L_.items():
            if hs: p(nm, c, 'loud at h', hs)
        for key in ('store_apply', 'store_direct', 'work_direct', 'store', 'work'):
            V = {}
            for c, hs in L_.items():
                R = sorted([q for q in A if q['code'] == c], key=lambda q: -q['h']); hs = [h for h in hs if h < R[0]['h']]; cut = max(hs, default=0)          # the coarsest size may be refused; else nothing finer than a loud run counts
                x = [(q[key], max(q['force'], q['cell'])) for q in R if 'force' in q and not q['undecided'] and q.get(key) and q['h'] > cut]
                if x and len(R) > 2: V[c] = x
            for c, d in ((c, d) for i, c in enumerate(sorted(V)) for d in sorted(V)[i+1:]):
                B = m.budgets([v[0] for v in V[c]], [v[0] for v in V[d]])
                if B is None: lo, hi = (c, d) if min(v[0] for v in V[c]) < min(v[0] for v in V[d]) else (d, c); p(nm, key, c, d, 'no common range: %s at its dearest %.2f, %s at its cheapest %.2f' % (lo, 100*max(V[lo])[1], hi, 100*min(V[hi])[1])); continue
                e = [(m.at_budget(*zip(*V[c]), b), m.at_budget(*zip(*V[d]), b)) for b in B]; p(nm, key, c, d, ' '.join('%.2g: %.2f %.2f' % (b, 100*x, 100*y) for b, (x, y) in zip(B, e)))
                for i, (x, y) in enumerate(e): S[key, c, d, i][0 if x*1.5 < y else 1 if y*1.5 < x else 2] += 1
    for (key, c, d, i), v in sorted(S.items()): p('%s, budget %d of 3: %s more than 1.5 times better in %d, %s in %d, neither %d' % (key, i+1, c, v[0], d, v[1], v[2]))
    p('\nSIZES at equal cells, first set, place off: median of A / B')
    for h in sorted({q['h'] for q in F if q['kind'] == 'rest'}, reverse=True):
        Q = {(q['code'], q['scene']): q for q in F if q['kind'] == 'rest' and q['h'] == h and q['place'] == 'off' and 'unknowns' in q}; C = sorted({k[0] for k in Q}); N = sorted({k[1] for k in Q})
        for a, b in ((a, b) for i, a in enumerate(C) for b in C[i+1:]):
            r = lambda k: [Q[a, n][k]/Q[b, n][k] for n in N if (a, n) in Q and (b, n) in Q and Q[a, n].get(k) and Q[b, n].get(k)]; p('h %g %s / %s:' % (h, a, b), '; '.join('%s %.2f (%.2f..%.2f)' % (k, med(x), min(x), max(x)) for k in ('unknowns', 'cells', 'points', 'store_apply', 'fill', 'store_direct', 'work_direct', 'store', 'work') for x in [r(k)] if x) or 'nothing')


if __name__ == '__main__': tables(main(sys.argv[1], sys.argv[2], [f for a in sys.argv[3:] for f in glob.glob(a, recursive=True)]))
