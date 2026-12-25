"""second set of experiments (fresh cases); python run2.py NAME FN [args]; writes out/NAME.json"""
import sys, json, os, time, numpy as np, scipy.linalg as sl, fs2 as fs
def gp(a): return None if a == 'far' else float(a)
def island_vel(st, v):
    """mean velocity of the left and right thirds of bar 0, and their difference (how the hinge flexes)"""
    g = st.g; n = st.sn[0]; t = (st.X[n, 0] - g.x0) / g.Lb; a, b = n[t < .3], n[t > .7]; return np.r_[v[2 * b].mean() - v[2 * a].mean(), v[2 * b + 1].mean() - v[2 * a + 1].mean()]
def hinge(gap):
    g = fs.Rig(gap=gp(gap), nbx=30, nby=4); out = []; X = g.X; t = (X[:, 0] - g.x0) / g.Lb; allm = np.ones(g.N, bool); right = t > 2 / 3 - 1e-9
    ref = None
    for e0, ratio in ((1., 1.), (1., 1e-3), (1., 1e-6), (1., 1e-9), (1., 1e-12), (1., 0.), (1e-4, 1e-6), (1e-4, 0.)):
        ef = fs.eps_field(g, 'hinge', e0, ratio); r = dict(gap=gap, e0=e0, ratio=ratio)
        for nm, fr in (('one', None), ('two', [allm, right])):
            try:
                st = fs.Step(g, ef, frames=fr); Hd, Z = st.defblock(); ev = np.linalg.eigvalsh(Hd); r['cond_' + nm] = float(ev[-1] / max(ev[0], 1e-300)); r['neg_' + nm] = int((ev < 1e-12 * ev[-1]).sum())
                o = st.solve_split(); o3 = st.solve_split(np.float32); v = st.vel(o); r['flex_' + nm] = island_vel(st, v).tolist(); r['f32_sig_' + nm] = fs.rel(o3['sig'], o['sig']); r['f32_v_' + nm] = fs.rel(st.vel(o3), v)
                if ratio > 0: p = st.plain(); r['plain_v_' + nm] = fs.rel(p['v'], v); r['flex_plain'] = island_vel(st, p['v']).tolist()
                r['steps_' + nm] = [st.outer(k, a)[0] for k, a in (('solid', 0), ('patch', .1))]
            except Exception as ex: r['err_' + nm] = repr(ex)[:120]
        out.append(r); print(r, flush=True)
    return out
def fresh(gap, rho, dt, dec):
    """a bar not used before: 3 x 0.1, 48 x 4 cells; uniform or graded softness along it; light or dense"""
    g = fs.Rig(gap=gp(gap), nbx=48, nby=4, Lb=3., Hb=.1); out = []
    for e in (1., 1e-2, 1e-4, 1e-8):
        st = fs.Step(g, fs.eps_field(g, 'grad', e, 1., float(dec)), dt=float(dt), rho_s=float(rho)); r = dict(gap=gap, eps=e, rho=float(rho), dt=float(dt), dec=float(dec))
        for k, a in (('solid', 0), ('patch', 0.), ('patch', .1), ('patch', .5), ('pfilm', 0), ('mass', 0)): r[f'{k}{a:g}'] = st.outer(k, a)[0]
        if gap != 'far':
            for nm, p1, a in (('rey_p2', False, 0), ('rey_own', True, 0), ('rey_own_faces', True, 1)): st.p1film = p1; r[nm] = st.outer('rey', a)[0]
        o = st.solve_split(); o3 = st.solve_split(np.float32); r['f32_sig'] = fs.rel(o3['sig'], o['sig']); r['f32_q'] = fs.rel(o3['q'], o['q']); out.append(r); print(r, flush=True)
    return out
def contact2(gc, eps):
    """two bars pressed together through springs kc and a fluid layer: frames (a) one a bar, (b) one for the pair + one for the upper bar"""
    g = fs.Rig(gap=.3, nbx=24, nby=4, two=float(gc)); out = []; X = g.X; allm = np.ones(g.N, bool); up = X[:, 1] > .3 + .2 + .5 * float(gc)
    def ld(X): q = np.zeros(2 * len(X)); u = X[:, 1] > .3 + .2 + .5 * float(gc); q[1::2] = np.where(u, -1., 1.) * (1 + .5 * np.cos(3 * X[:, 0])) + .2; q[0::2] = .3 * np.where(u, 1., -1.) + .1; return q
    for kc in (0., 1e2, 1e4, 1e6, 1e8, 1e10, 1e12):
        r = dict(gc=float(gc), eps=float(eps), kc=kc)
        for nm, fr in (('bars', None), ('pair', [allm, up])):
            st = fs.Step(g, fs.eps_field(g, 'uni', float(eps)), kc=kc, load=ld, frames=fr); o = st.solve_split(); o3 = st.solve_split(np.float32); v = st.vel(o)
            r['f32_v_' + nm] = fs.rel(st.vel(o3), v); r['f32_sig_' + nm] = fs.rel(o3['sig'], o['sig']) if float(eps) > 0 else None; r['steps_' + nm] = [st.outer(k, a)[0] for k, a in (('solid', 0), ('patch', .1))]
            if nm == 'bars': v0 = v
            else: r['pair_against_bars'] = fs.rel(v, v0)
        out.append(r); print(r, flush=True)
    return out
if __name__ == '__main__':
    name, fn, *a = sys.argv[1:]; t = time.time(); res = globals()[fn](*a); os.makedirs('out', exist_ok=True)
    json.dump(dict(name=name, fn=fn, args=a, sec=round(time.time() - t, 1), rows=res), open(f'out/{name}.json', 'w'))
