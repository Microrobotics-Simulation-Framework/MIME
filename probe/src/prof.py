"""prof.py: where a step's time goes. python prof.py OUT.json SCENE POINT STEP STEPS [level=1]"""
import sys, json, time, numpy as np
import tick as tk, pypardiso; tk.pardiso(pypardiso.PyPardisoSolver)
import kern as kn, form as fo, step as st, soft as so, scene10 as sc, run as rn
def groups(r, X, W, ptr, tag, grp, off, *a):
    """points, and multiply-adds x 2 of the local products: nal functions of small triangles, nd amounts, per group"""
    fz, zc, want, own = a[6], a[8], a[-4], a[-7]; n = len(X); p = ptr[grp[1:]]-ptr[grp[:-1]]; t = tag[grp[:-1]]; on = t >= 0; f = np.where(on, fz[np.maximum(t, 0)], 0); allin = (f[:, 1:] == 2).any(1); skip = allin & ~(f[:, 0] > 0); rig = (zc >= 0)[1:]
    nal = (on[:, 1:]*(10+4*rig)).sum(1)+10*(~skip); nd = (on[:, 1:]*(12+4*rig)).sum(1)+12*(~skip); k = (1 if want & 1 else 0)+(1 if want & 2 else 0)+(1 if want & 4 else 0); w = {1: 'M', 3: 'MK', 4: 'N', 8: 'alarm'}[want]
    tk.N['points '+w] += n; tk.N['Gflop gram '+w] += k*(4*p*nal**2).sum()/1e9; tk.N['Gflop table '+w] += k*(2*nal**2*nd+2*nal*nd**2).sum()/1e9; tk.N['groups '+w] += len(p); tk.N['pieces '+w] += len(tag); tk.N['mean nal '+w] = float((p*nal).sum()/n); nb = on.sum(1)
    alone = (nb == 1) & on[:, 0]; lay = np.array([p[(nb == 1) & on[:, 0]].sum(), p[(f[:, 1:] == 2).any(1) & ((f > 0).sum(1) == 1)].sum(), p[(f > 0).sum(1) > 1].sum()])/n; tk.N['share room alone '+w], tk.N['share coat alone '+w], tk.N['share fade '+w] = map(float, lay)
def main(a):
    out, name, pt, dt, n = a[:5]; o = dict(z.split('=') for z in a[5:]); lev = float(o.get('level', 1)); dt = float(dt); soft = name.startswith(('glide_soft', 'release', 'slide', 'press'))
    for f, l in (('cut', 'cut'), ('film', 'cut'), ('between', 'cut'), ('points', 'cut'), ('blocks', 'cut')): tk.patch(kn, f, l)
    tk.patch(kn, 'sums', lambda *b: 'sums '+{1: 'M', 3: 'MK', 4: 'N', 8: 'alarm'}[b[-4]], groups)
    for f, l in (('pieces', 'arrays: pieces'), ('place', 'arrays: places'), ('sums', 'arrays: sparse from blocks'), ('weakm', 'arrays: weak law')): tk.patch(fo.Form, f, l)
    tk.patch(st, 'told_solve', 'arrays: round the solves'); tk.patch(st, 'factor', 'arrays: round the solves')
    log = []
    def keep(h): z = tk.take(); z.update(wall=h['wall'], trials=h.get('trials', h.get('repeats', 1)), points=h.get('points'), time=h['t'], gap=h.get('gap')); z['t']['rest of the step'] = h['wall']-sum(z['t'].values()); log.append(z); json.dump(dict(scene=name, point=pt, dt=dt, level=lev, n=N, soft=soft, steps=log), open(out, 'w')); print('%s wall %.2f trials %s' % (h['t'], h['wall'], z['trials']), {k: round(v, 3) for k, v in sorted(z['t'].items(), key=lambda q: -q[1])}, flush=True)
    if soft:
        old = so.Soft.advance
        def adv(s, dt): global N; N = s.F.n; tk.take(); h = old(s, dt); keep(h); return h
        so.Soft.advance = adv; so.main(['soft_scenes.json', name, str(dt), 'x.json', 'steps='+n, 'level=%g' % lev])
    else:
        old = st.March.advance
        def adv(s, dt, deep=0):
            global N; N = s.F.n
            if deep == 0: tk.take()
            k = len(s.hist); h = old(s, dt, deep)
            if deep == 0: h2 = dict(h); h2['wall'] = sum(q['wall'] for q in s.hist[k:]); h2['trials'] = sum(q['trials'] for q in s.hist[k:]); keep(h2)
            return h
        st.March.advance = adv; rn.main(['scenes.json', name, pt, str(dt), 'x.json', 'steps='+n, 'level=%g' % lev])
    print({k: round(v, 4) for k, v in sorted(log[-1]['n'].items())})
N = 0
if __name__ == '__main__': main(sys.argv[1:])
