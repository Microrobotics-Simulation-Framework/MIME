"""python acase.py OUT.json key=value ... | ... : cases of cases.json by the form under test (one2b / two). Keys: case, h, H, dt, T, soft (scale; -1 keeps the case's), rho, mu, spin, Wx, Wy, wide_box"""
import sys, json, gzip, time, numpy as np, scipy.sparse as sp, one2b, two, reg, solid as So, shapes as sh
ALL = json.load(open('cases.json')); D = dict(case='disc', h=1., H=.5, dt=.04, T=0., soft=-1., rho=-1., mu=-1., spin=1, Wx=0., Wy=0., grow=0., vs=1., part=.75, rf=1., budget=3000.)
def meshes(b, H): P = sh.turn(sh.outline(b['kind'], H, **b['kw']), b['th']); return sh.body_mesh(P, H)
def build(p):
    c = json.loads(json.dumps(ALL[p['case']])); g = p['grow']; box = np.array(c['box']) + 2 * g; mu = c['mu'] if p['mu'] < 0 else p['mu']; B = c['bodies']
    for b in B:
        b['c'] = (np.array(b['c']) + g).tolist(); b['v'] = (p['vs'] * np.array(b['v'])).tolist(); b['acc'] = (p['vs'] * np.array(b['acc'])).tolist(); b['soft'] = b['soft'] if p['soft'] < 0 else p['soft']; b['rho'] = b['rho'] if p['rho'] < 0 else p['rho']
    st = sh.field([(b['c'], *b['v'], b['Rc'], b['wide']) for b in B]); M = [meshes(b, p['H']) for b in B]
    if len(B) == 1: b = B[0]; r = one2b.Run(*M[0], np.array(b['c']), box, p['h'], p['dt'], p['rf'], mu, b['rho'], b['G'], b['lam'], b['soft'], st, spin=bool(p['spin']), W=(p['Wx'], p['Wy']), part=p['part']); r.B = [r]
    else: r = two.Many([two.Body(*m, np.array(b['c']), b['rho'], b['G'], b['lam'], b['soft'], 'maj') for m, b in zip(M, B)], box, p['h'], p['dt'], p['rf'], mu, st, p['part'])
    return r, c, box
def spin_of(b, v):                                            # angular momentum over inertia of the present shape
    r = b.x() - b.c; a = np.stack([-r[:, 1], r[:, 0]], 1).ravel(); m = b.S.M @ a; return float(m @ v) / float(m @ a)
def main(p):
    t0 = time.time(); r, c, box = build(p); T = p['T'] or c['T']; n = int(round(T / p['dt'])); one = len(r.B) == 1; o = np.r_[0, np.cumsum([2 * b.S.N for b in r.B])]; M = r.S.M if one else r.M; acc = np.concatenate([np.tile(b['acc'], q.S.N) for b, q in zip(c['bodies'], r.B)]); stop = 'end'; E0 = r.E0; E = [E0]; Wk = []; out = []; tot = []; bad = 0
    fl = lambda: r.b.sum((0, 1))                              # fluid's momentum just before a solve
    for i in range(n):
        v0 = r.v.copy(); r.v = r.v + p['dt'] * acc
        try: l = r.step()
        except Exception as e: stop = repr(e)[:160]; break
        out.append([[*b.c, *(np.array(l['U'][:2] if one else l['U'][3 * k:3 * k + 2])), spin_of(b, r.v[o[k]:o[k + 1]]), b.th] for k, b in enumerate(r.B)]); E.append(l['E']); vn = r.vn if one else None; bad += l['res'] > 1e-9
        # work of the outside force: with the solve's own velocity (centre of mass: gauge keeps the shape rate out of it)
        Wk.append(sum(p['dt'] * b.S.mass * float(np.dot(q['acc'], out[-1][k][2:4])) for k, (b, q) in enumerate(zip(r.B, c['bodies']))))
        if time.time() - t0 > p['budget']: stop = 'budget'; break
    L = r.log; keep = [k for k in ('fit', 'visc', 'gap', 'gapc', 'led', 'tr', 'carry', 'lm', 'cover', 'it', 'res', 'Jmin', 'Jmax', 'qs', 'dtr', 'dsk', 'dsu', 'dca', 'area', 'film', 'sym', 'npoly', 'Ee') if L and k in L[0]]
    return dict(p=p, mu=r.mu, stop=stop, steps=len(L), want=n, E0=E0, E=E, Wk=Wk, r=out, nodes=[b.S.N for b in r.B], mass=[float(b.S.mass) for b in r.B], area0=[float(b.S.A.sum()) for b in r.B], log={k: [q[k] for q in L] for k in keep}, unconv=int(bad), seconds=time.time() - t0, P0=(M @ r.v).reshape(-1, 2).sum(0).tolist())
def show(o):
    p = o['p']; s = ' '.join(f'{k}={v:g}' if not isinstance(v, str) else v for k, v in p.items() if v != D[k] or k == 'case')
    if not o['steps']: return s + ' ' + o['stop']
    g = {k: np.array(v) for k, v in o['log'].items()}; d = np.diff(o['E']) - o['Wk']; E0 = o['E0'] or 1.; m = lambda k: abs(g[k]).max() / E0
    return s + f" | {o['steps']}/{o['want']} {o['stop']} {o['seconds']:.0f}s | rise {d.max() / E0:+.1e} up {(d > 1e-12 * E0).sum()} E {o['E'][-1] / E0:.4f} | led {m('led'):.0e} tr {m('tr'):.0e} ca {m('carry'):.0e} lm {g['lm'].max():.0e} cover {abs(g['cover']).max():.0e} | min fit {g['fit'].min() / E0:+.0e} gap {g['gap'].min() / E0:+.0e} spin {g['gapc'].min() / E0:+.0e} | it {g['it'].max()} res {g['res'].max():.0e} unconv {o['unconv']} J {g['Jmin'].min():.2f} {g['Jmax'].max():.2f} | " + ' ; '.join(' '.join('%.5f' % z for z in b) for b in o['r'][-1])
if __name__ == '__main__':
    res = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); p[k] = v if k == 'case' else float(v)
        try: o = main(p)
        except Exception as e: o = dict(p=p, stop=repr(e)[:160], steps=0)
        res.append(o); print(show(o), flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(res, f)
