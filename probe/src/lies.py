"""lies.py WAY: pair HARD, step .05, on six lies of the grid. WAY: 1, 2 (passes) or rub (second pass to the flow after friction)."""
import sys, json, numpy as np
import march, form as fm, step as st
D = json.load(open('open_scenes.json'))['pair']; V = np.array(D['move']['V'], float); L = dict(built={}, turned_0245=dict(a=.0245), turned_05=dict(a=.05), layer_015=dict(s_n=.015), sides_32=dict(n=32), sides_96=dict(n=96)); way = sys.argv[1]; out = {}
for name, k in L.items():
    q0 = np.array(D['q0'], float); q0[1, 2] = k.pop('a', 0.); B = [fm.room(*D['room'], .125, .6, .25, 1., .5)]+[fm.disc(.8, .25, n=k.get('n', 64), s_n=k.get('s_n')) for i in range(2)]; S = st.Sim(fm.Form(B, 1., 1000., 2.5e-6), q0, [True]*2, 1 if way == '1' else 2); S.rub = way == 'rub'; t, F = [], []; p = lambda t: q0+march.ramp(t)[0]*V; r = lambda t: march.ramp(t)[1]*V
    for i in range(18): x = i*.05; f, b = S.step(.05, p(x+.05), r(x+.05), lambda s: (p(x+s*.05).ravel(), r(x+s*.05).ravel())); S.accept(); t.append(x+.05); F.append(f.ravel().tolist())
    out[name] = dict(scene='pair', point='HARD', t=t, F=F); json.dump(out, open('lies.json', 'w')); print(way, name, 'force x of body 1 at .3 to .6', np.array(F)[5:12, 0].round(0), 'largest force', round(max(np.hypot(a[0], a[1]) for a in F)), 'alarm', S.alarm(), S.alarms, flush=True)
