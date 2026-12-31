import numpy as np, multi as m, sc, jm, json, time
d = sc.load('S2'); s, p, r, _ = sc.form(d, dict(H='.5')); a = m.march2(s, .05, .3, p, r); t = time.time(); G = jm.Go(s, .05, p, r); b = G.run(.3); print('same as march2', max(abs(np.ravel(u['F']) - v['F']).max() / abs(v['F']).max() for u, v in zip(a, b)), 'sec a step', (time.time() - t) / 6)
