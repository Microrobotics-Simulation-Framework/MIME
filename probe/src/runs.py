"""runs.py: more patches on the leaf level: lines of cut leaves. One rule for every leaf that a wall cuts, whatever its size.
A run along an axis: a longest chain of cells of one level, each next to the last along that axis, that are cut leaves. Its patch: the functions whose support lies in the run's leaves, the leaves across each one's largest wet face ('home'), and
ends=1: the leaves next to the run's two ends and those across the same face from them.
levels='strip': the cells of a chain of level k may also be refined cells that hold cut leaves (all their leaves come in); a chain needs one leaf of level k. 'stop': chains end at a change of level."""
import numpy as np, mg

def index(S):
    at = {(int(k),) + tuple(int(c) for c in x): i for i, (k, x) in enumerate(S.leaf)}; kids = {}
    for i, (k, x) in enumerate(S.leaf):
        for q in range(k): kids.setdefault((q,) + tuple(int(c) >> k - q for c in x), []).append(i)
    return at, kids

def here(S, at, kids, k, y, a=None, sd=None):
    """leaves in the lattice cell (k, y); if it is refined and a face (a, sd) is given, only those that touch that face"""
    for q in range(k, -1, -1):
        i = at.get((q,) + tuple(int(c) >> k - q for c in y))
        if i is not None: return [i]
    v = kids.get((k,) + tuple(int(c) for c in y), [])
    if a is None: return list(v)
    out = []
    for i in v:
        q, x = S.leaf[i]; m = 2**(q - k)
        if int(x[a]) == int(y[a]) * m + (m - 1 if sd else 0): out.append(i)
    return out

def runs(S, ends=0, levels='stop', width=1):
    at, kids = index(S); H = mg.homes(S); cut = np.array([S.piv[i, 0] < (S.h0 / 2.**k)**3 * (1 - 1e-12) for i, (k, x) in enumerate(S.leaf)]); out = []; info = []
    def home(i):
        if H[i] is None: return []
        k, x = S.leaf[i]; d = np.array(H[i]) - np.array(x); a = int(np.flatnonzero(d)[0]); return here(S, at, kids, k, H[i], a, 0 if d[a] > 0 else 1)
    for k in range(S.L + 1):
        ok = {tuple(int(c) for c in x): [i] for i, (q, x) in enumerate(S.leaf) if q == k and cut[i]}; own = set(ok)
        if levels == 'strip':
            for (q, *x), v in kids.items():
                if q == k and cut[v].any(): ok[tuple(x)] = [i for i in v if cut[i]]
        for a in range(3):
            e = np.eye(3, dtype=int)[a]; step = lambda x, t: tuple(int(c) for c in np.array(x) + t * e)
            for x in ok:
                if step(x, -1) in ok: continue
                c = [x]
                while step(c[-1], 1) in ok: c.append(step(c[-1], 1))
                if not any(y in own for y in c): continue
                T = set(i for y in c for i in ok[y]); base = list(T)
                for i in base: T.update(home(i))
                if ends:
                    for y, t in ((c[0], -1), (c[-1], 1)):
                        for i in ok[y]:
                            q, z = S.leaf[i]
                            if q > k and (int(z[a]) >> (q - k)) != y[a]: continue
                            m = 2**(q - k)
                            if q > k and int(z[a]) != y[a] * m + (m - 1 if t > 0 else 0): continue
                            w = step(z, t); T.update(here(S, at, kids, q, w, a, 0 if t > 0 else 1))
                            if H[i] is not None and np.array(H[i])[a] == z[a]: T.update(here(S, at, kids, q, step(H[i], t), a, 0 if t > 0 else 1))
                out.append(np.array(sorted(T))); info.append((k, a, len(c), len(T)))
    return out, info

def tubes(S, shape='tube', levels='stop'):
    """no home cell and no comparison. 'tube': for each lattice line along an axis the four cells round it; 'pair': for each two neighbouring rows of cells along an axis. A station along the line belongs to the run if one of its cells is a cut leaf (of this level; with 'strip' also a
    refined cell that holds one, and a run needs one leaf of this level). A run is a longest chain of such stations; its patch: the functions inside the run's leaves. Sets inside another patch are dropped by the solver."""
    at, kids = index(S); cut = np.array([S.piv[i, 0] < (S.h0 / 2.**k)**3 * (1 - 1e-12) for i, (k, x) in enumerate(S.leaf)]); out, info = [], []
    for k in range(S.L + 1):
        ok = {tuple(int(c) for c in x) for i, (q, x) in enumerate(S.leaf) if q == k and cut[i]}; own = set(ok)
        if levels == 'strip': ok |= {t[1:] for t, v in kids.items() if t[0] == k and cut[v].any()}
        for a in range(3):
            b, c = [q for q in range(3) if q != a]; st = {}
            for x in ok:
                for sh in (((0, 0), (0, 1), (1, 0), (1, 1)) if shape == 'tube' else ('b0', 'b1', 'c0', 'c1')):
                    if shape == 'tube': key = ('t', x[b] + sh[0], x[c] + sh[1])                                  # the lattice line's two indices
                    else: key = ('b', x[b] + int(sh[1]), x[c]) if sh[0] == 'b' else ('c', x[b], x[c] + int(sh[1]))    # the face between two rows
                    st.setdefault(key, set()).add(x[a])
            for (t, i, j), z in st.items():
                rows = [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)] if t == 't' else [(i - 1, j), (i, j)] if t == 'b' else [(i, j - 1), (i, j)]
                z = sorted(z); g = np.split(np.array(z), np.flatnonzero(np.diff(z) > 1) + 1)
                for run in g:
                    T = set(); has = False
                    for u in run:
                        for p, q in rows:
                            y = np.empty(3, int); y[a], y[b], y[c] = u, p, q; has |= tuple(y.tolist()) in own; T.update(here(S, at, kids, k, y))
                    if has: out.append(np.array(sorted(T))); info.append((k, a, len(run), len(T)))
    return out, info

def sets(S, arm):
    """plain; run, runE, strip, stripE; tube, tubeS, pair, pairS (S: through changes of level)"""
    if arm == 'plain' or arm[:5] == 'chain': return None, []
    if arm[:4] in ('tube', 'pair'): return tubes(S, arm[:4], 'strip' if arm[-1] == 'S' else 'stop')
    return runs(S, int(arm[-1] == 'E'), 'strip' if arm[:5] == 'strip' else 'stop')
