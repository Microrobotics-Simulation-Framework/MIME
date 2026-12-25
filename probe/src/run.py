"""experiments of this seat; python run.py NAME [args]; writes out/NAME.json"""
import sys, json, os, time, numpy as np, scipy.linalg as sl, fs
EPS = [1., 1e-2, 1e-4, 1e-6, 1e-8, 1e-12]
def gp(a): return None if a == 'far' else float(a)
def film(gap, nbx=32, nby=4, nf=2):
    g = fs.Rig(gap=gp(gap), nbx=int(nbx), nby=int(nby), nf=int(nf)); out = []
    for e in EPS:
        st = fs.Step(g, fs.eps_field(g, 'uni', e)); r = dict(gap=gap, eps=e, nf=int(nf), nbx=int(nbx))
        for k, a in (('solid', 0), ('patch', 0.), ('patch', .1), ('patch', .5), ('diag', 0), ('mass', 0)): r[f'{k}{a:g}'] = st.outer(k, a)[0]
        out.append(r); print(r, flush=True)
    return out
def light(gap, rho, dt):
    g = fs.Rig(gap=gp(gap), nbx=32, nby=4); out = []
    for e in EPS:
        st = fs.Step(g, fs.eps_field(g, 'uni', e), dt=float(dt), rho_s=float(rho)); r = dict(gap=gap, eps=e, rho=float(rho), dt=float(dt))
        for k, a in (('solid', 0), ('mass', 0), ('diag', 0), ('patch', 0.), ('patch', .1), ('patch', .5), ('patch', 1.)): r[f'{k}{a:g}'] = st.outer(k, a)[0]
        out.append(r); print(r, flush=True)
    return out
def graded(gap, nbx=32, nby=4):
    g = fs.Rig(gap=gp(gap), nbx=int(nbx), nby=int(nby)); out = []
    cases = [('uni', 1., 1., 0.), ('uni', 1e-6, 1., 0.), ('grad', 1., 1., 6.), ('grad', 1., 1., 12.), ('grad', 1e-3, 1., 6.), ('two', 1., 1e-6, 0.), ('two', 1., 1e-12, 0.), ('two', 1., 0., 0.), ('two', 1e-4, 1e-8, 0.)]
    for kind, e0, ratio, dec in cases:
        ef = fs.eps_field(g, kind, e0, ratio, dec); st = fs.Step(g, ef); r = dict(gap=gap, kind=kind, e0=e0, ratio=ratio, dec=dec)
        Hd, Z = st.defblock(); ev = np.linalg.eigvalsh(Hd); r['cond_def'] = float(ev[-1] / ev[0]); dd = 1 / np.sqrt(np.diag(Hd)); ev = np.linalg.eigvalsh(Hd * dd[:, None] * dd); r['cond_def_diag'] = float(ev[-1] / ev[0])
        o = st.solve_split(); o3 = st.solve_split(np.float32); r['f32_sig'] = fs.rel(o3['sig'], o['sig']); r['f32_q'] = fs.rel(o3['q'], o['q']); c = np.flatnonzero(g.body >= 0); stiff = ef[c] <= ef[c].min() * 1.0001
        r['f32_sig_stiff'] = fs.rel(o3['sig'][stiff], o['sig'][stiff]); r['bmax_stiff_nodes'] = float(abs(o['b'][st.d <= st.d.min()]).max())
        if ef[c].min() > 0:
            p = st.plain(); p3 = st.plain(np.float32); r['plain_v'] = fs.rel(p['v'], st.vel(o)); r['plain_f32_sig'] = fs.rel(p3['sig'], p['sig']); r['plain_f32_sig_stiff'] = fs.rel(p3['sig'][stiff], p['sig'][stiff])
        for k, a in (('solid', 0), ('patch', 0.), ('patch', .5)): r[f'{k}{a:g}'] = st.outer(k, a)[0]
        out.append(r); print(r, flush=True)
    return out
def order(gap, nf=2):
    g = fs.Rig(gap=gp(gap), nbx=32, nby=4, nf=int(nf)); out = []; st = fs.Step(g, fs.eps_field(g, 'uni', 0.)); o0 = st.solve_split(); q0 = o0['q']; v0 = st.vel(o0)
    for k in np.arange(0, 12.01, .5):
        e = 10. ** -k; st = fs.Step(g, fs.eps_field(g, 'uni', e)); o = st.solve_split(); o3 = st.solve_split(np.float32); dq = o['q'] - q0
        r = dict(gap=gap, eps=e, dq=dq.tolist(), dq_over_eps=(dq / e).tolist(), f32_q=fs.rel(o3['q'], o['q']), f32_dq=float(abs(o3['q'] - o['q']).max()), dv=float(abs(st.vel(o) - v0).max())); out.append(r); print(r, flush=True)
    return out
def f32law(gap, nbx, nby, nf=2):
    g = fs.Rig(gap=gp(gap), nbx=int(nbx), nby=int(nby), nf=int(nf)); out = []
    for e in (1., 1e-4, 1e-8):
        st = fs.Step(g, fs.eps_field(g, 'uni', e)); o = st.solve_split(); r = dict(gap=gap, nbx=int(nbx), nby=int(nby), eps=e, nb=st.nbd)
        for ref in (0, 2): o3 = st.solve_split(np.float32, ref); r[f'sig_ref{ref}'] = fs.rel(o3['sig'], o['sig']); r[f'q_ref{ref}'] = fs.rel(o3['q'], o['q']); r[f'b_ref{ref}'] = fs.rel(o3['b'], o['b'])
        b32 = o['b'].astype(np.float32); r['sig_of_rounded_b'] = fs.rel(st.stress_b(b32), o['sig'])                 # error of differentiating a rounded field alone
        p = st.plain(); p3 = st.plain(np.float32); r['plain_sig'] = fs.rel(p3['sig'], p['sig']); r['plain_sig_of_rounded_v'] = fs.rel(st.strain(p['v'].astype(np.float32)) * np.float32(st.dt / np.sqrt(e)), p['sig'])
        if st.nbd <= 5000 and e == 1.:
            Hd, Z = st.defblock(); ev = np.linalg.eigvalsh(Hd); r['cond_def'] = float(ev[-1] / ev[0])
        out.append(r); print(r, flush=True)
    return out
def contact(gc, eps):
    g = fs.Rig(gap=.5, nbx=32, nby=4, two=float(gc)); out = []
    def ld(X): q = np.zeros(2 * len(X)); up = X[:, 1] > .5 + .2 + .5 * float(gc); q[1::2] = np.where(up, -1., 1.) * (1 + .5 * np.cos(3 * X[:, 0])); q[0::2] = .3 * np.where(up, 1., -1.); return q
    for kc in (0., 1., 1e2, 1e4, 1e6, 1e8, 1e10):
        st = fs.Step(g, fs.eps_field(g, 'uni', float(eps)), kc=kc, load=ld); r = dict(gc=float(gc), eps=float(eps), kc=kc)
        for k, a in (('solid0', 0), ('solid', 0), ('patch', 0.), ('patch', .5)): r[f'{k}{a:g}'] = st.outer(k, a)[0]
        o = st.solve_split(); o3 = st.solve_split(np.float32); r['f32_sig'] = fs.rel(o3['sig'], o['sig']); r['f32_q'] = fs.rel(o3['q'], o['q']); r['q'] = o['q'].tolist()
        out.append(r); print(r, flush=True)
    return out
if __name__ == '__main__':
    name, fn, *a = sys.argv[1:]; t = time.time(); res = globals()[fn](*a); os.makedirs('out', exist_ok=True)
    json.dump(dict(name=name, fn=fn, args=a, sec=round(time.time() - t, 1), rows=res), open(f'out/{name}.json', 'w'))
