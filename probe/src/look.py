"""small move, small change on fresh scenes: python look.py FORM KIND H A PLACES [more]: scan, bisect the three intervals that stand out, then the same three again with more points"""
import sys, json, os, numpy as np, near, t1, fresh, iface
def swirl(W, H):
    def f(X): x, y = X[:, 0], X[:, 1]; f_, g = x*(W-x), y*(H-y); return np.stack([f_**2*2*g*(H-2*y), -g**2*2*f_*(W-2*x)], 1)/m
    m = 1.; q = np.linspace(0, 1, 60); m = np.hypot(*f(np.stack([a.ravel() for a in np.meshgrid(W*q, H*q)], 1)).T).max(); return f
def ask(form, k, h, a):
    f = fresh.moved(k, h); H = np.array(f(0)['wall']['hull']).max(0); X = t1.points()/[9, 6]*H; n = 3*iface.nbody(f(0)); u = np.eye(n).reshape(n, -1, 3).tolist(); w = [None]*n
    if a: u.append(np.zeros((n//3, 3)).tolist()); w.append(swirl(*H))
    return lambda s: form.near(f(s), np.zeros((n//3, 3)), fresh.OFF, h, u, w, a, X)
if __name__ == '__main__':
    fm, k, h, a, N = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:5]), int(sys.argv[5]); os.makedirs('out', exist_ok=True); form = near.FORMS[fm](); y = ask(form, k, h, a); r = dict(form=fm, scene=k, h=h, a=a); r.update(t1.search(y, N)); r['verdict'] = t1.verdict(r); name = 'out/look_%s_%s_%g_%g.json' % (fm, k, h, a)
    y0 = ask(form, k, h, 100.); m = len(r['E'][0])-(1 if a else 0); r['force'] = (2*np.mean([y0(s)[0][:m] for s in (.2, .5, .8)], 0)).tolist()          # mean force from rest at density 100, one length a unit time
    if a: E = np.array(r['E'])[:, :m]; b = E[2:]-2*E[1:-1]+E[:-2]; md = np.array([np.median(b[max(i-2, 0):i+3], 0) for i in range(len(b))]); r['kick'] = (100/a*np.abs(b-md).max(0)*N/(1.5*h)/np.array(r['force'])).tolist()
    print(json.dumps(r['verdict']), 'kick', r.get('kick'), 'spread', r['spread'], 'sec', r['sec'], flush=True)
    for R in r['zoom']: print(' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in R))
    json.dump(r, open(name, 'w'))
    if 'more' in sys.argv:
        import acc; acc.setmore(fm); L = t1.Look(y); L.e = np.abs(np.array(r['E'])).mean(0); r['again'] = []; x = r['x']
        L(.31); L(.62); v = np.sqrt(np.mean([(c[1]**2).sum(1) for c in L.c.values()], 0)); L.v = v
        for R in r['zoom']:
            z, m, Q = R[0]['at'], R[0]['m'], []; Q.append(dict(at=z, m=m, d=t1.size(L.inc(z, z+m))))
            while m > 1.01e-6:
                m /= 4; g = [z+j*m for j in range(5)]; G = [L.inc(p, q) for p, q in zip(g[:-1], g[1:])]; med = tuple(np.median([c[i] for c in G], 0) for i in (0, 1)); j = int(np.argmax([t1.both((c[0]-med[0], c[1]-med[1])) for c in G])); z = g[j]; Q.append(dict(at=z, m=m, d=t1.size(G[j])))
            z = R[-1]; r['again'].append(dict(zoom=Q, same_place=t1.size(L.inc(z['at'], z['at']+z['m'])))); print('more points', ' '.join('%.0e:%.1e,%.1e' % (q['m'], *q['d']) for q in Q), 'at the first place', r['again'][-1]['same_place'], flush=True); json.dump(r, open(name, 'w'))
