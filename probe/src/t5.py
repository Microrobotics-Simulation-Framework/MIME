"""cures tried in the 2-D model. Arms: name:e:nx[:opt...]"""
import sys, json, numpy as np, m2
def strips(m, k):
    """patches along the layer: every run of k sliver cells with the cells above them (all starts), added to the usual patches"""
    L = m2.leaf_level(m); S = m2.supports(L); ds = sorted(set(S), key=lambda x: (-len(x), sorted(x))); groups = []
    for x in ds:
        if not any(x <= y for y in groups): groups.append(x)
    nx = m.g.nx; add = []
    for i0 in range(0, nx - k + 1):
        add.append(frozenset(m.cid[(i, j)] for i in range(i0, i0 + k) for j in (-1, 0) if (i, j) in m.cid))
    groups = [x for x in groups if not any(x <= y for y in add)] + add
    return sorted(groups, key=lambda x: sorted(x))
def saw(m, Z):
    """the slowest function of the plain solver is handed over as one extra coarse function (mechanism test only)"""
    return Z
def store(sv):
    """stored numbers: leaf patches' factors; and for each tree by level: functions, patch factors, transfer entries (non-zero), last factor"""
    nz = lambda A: int((A != 0).sum())
    return dict(leaf_fn=int(sv.L0.D.shape[1]), leaf_patch=int(sum(Y.size for C, Y in sv.pat)), trees=[dict(fn=[int(L.D.shape[1]) for L in h.lv[1:]], patch=[int(sum(Y.size for C, Y in p)) for p in h.pat[1:]],
                transfer=[nz(L.P) for L in h.lv[1:]], root=[nz(L.D) for L in h.lv[1:]], last=int(h.Ylast.size)) for h in sv.h])
def run(arm, e, nx, sig=0.0, half=None, ny=3, scaled=True, kcut=1e-10, et=None):
    g = m2.Geo(nx=nx, ny=ny, e=e, sig=sig, half=half, yt=(None if et is None else ny - 1 + et)); m = m2.Model(g, scaled=scaled and e > 0 and sig == 0 and half is None)
    kw = dict(kcut=kcut)
    if arm == 'plain': sv = m2.Solver2(m, **kw)
    elif arm == 'up': sv = m2.Solver2(m, aligns=((0, 1),), **kw)
    elif arm == 'big': sv = m2.Solver2(m, home=m2.homes(m), **kw)
    elif arm == 'two': sv = m2.Solver2(m, aligns=((0, 0), (1, 1)), **kw)
    elif arm == 'twoj': sv = m2.Solver2(m, aligns=((0, 0), (0, 1)), **kw)
    elif arm.startswith('strip'): sv = m2.Solver2(m, groups=strips(m, int(arm[5:])), **kw)
    elif arm.startswith('saw'):
        s0 = m2.Solver2(m, nlev=2, **kw); lam, V, inf = m2.spectrum(m, s0); sv = m2.Solver2(m, nlev=2, extra=V[:, :int(arm[3:])], **kw)
    st = store(sv); lam, V, inf = m2.spectrum(m, sv); v = V[:, 0]; y = m.D @ v; en = np.array([(y[b] ** 2).sum() for b in m.blk]); jj = np.array([j for (i, j) in m.cells])
    nslow = int((lam < 0.1).sum()); cut = sum(d['cut'] for d in sv.stat['patch']) + sum(d['cut'] for h in sv.h for d in h.stat['merge'] + h.stat['patch'])
    sh = sum(d.get('short', 0) for h in sv.h for d in h.stat['merge'])
    rec = dict(arm=arm, e=e, nx=nx, sig=sig, half=half, ny=ny, et=et, n=int(m.D.shape[1]), ker=int(inf['nker']), least=float(lam[0]), l2=float(lam[1]), l3=float(lam[2]), top=float(lam[-1]), under01=nslow,
               steps=m2.cgsteps(lam), store=st, lay=float(en[jj == -1].sum() / en.sum()), above=float(en[jj == 0].sum() / en.sum()), cut=int(cut), short=int(sh), asym=float(inf['asym']), rows=float(inf['rowsX']))
    print(json.dumps(rec), flush=True); return rec
if __name__ == '__main__':
    out = None
    for a in sys.argv[1:]:
        if a.startswith('out='): out = open(a[4:], 'a'); continue
        p = a.split(':'); kw = {}
        for q in p[3:]:
            k, v = q.split('='); kw[k] = float(v) if k in ('sig', 'half', 'kcut', 'et') else int(v)
        try: r = run(p[0], float(p[1]), int(p[2]), **kw)
        except Exception as ex: r = dict(arm=a, error=repr(ex)); print(json.dumps(r), flush=True)
        if out: out.write(json.dumps(r) + '\n'); out.flush()
