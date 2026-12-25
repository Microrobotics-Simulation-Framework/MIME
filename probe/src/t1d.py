import sys, json, time
from g1d import *
P = lambda *a: print(*a, flush=True)
T = dict(bar=.8, porous=.8, vac=1.2, gas=.8, wall=.5)
REF = {}
def ref(name, dt, n=2048):
    if (name, dt) not in REF: REF[name, dt] = runM(name, n, dt, T[name.split('-')[0]])
    return REF[name, dt]
def row(name, N, ratio, cfl, rule, fine=True, **k):
    dt = cfl / N; dt = T[name.split('-')[0]] / round(T[name.split('-')[0]] / dt); o = run(name, N, ratio, dt, T[name.split('-')[0]], rule, **k)
    if o['stop'] != 'end': P(json.dumps(dict(case=name, N=N, ratio=ratio, cfl=cfl, rule=rule, stop=o['stop'], k=o['k'], **{a: b for a, b in k.items()}))); return
    rs = ref(name, dt); rf = ref(name, 1 / 4096. if name[:4] != 'vac' else 1.2 / 4915); e = err(o, rs); f = err(o, rf)
    M = runM(name, N * ratio, dt, T[name.split('-')[0]]) if ratio * N > 4 else None
    P(json.dumps(dict(case=name, N=N, ratio=ratio, cfl=cfl, rule=rule, stop='end', ev=e[0], ex=e[1], evt=f[0], E=o['E'], Eref=rs['E'], EM=M['E'], upM=M['up'], T=o['T'], Tup=o['Tup'], Tn=int(o['Tn']), steps=int(round(T[name.split('-')[0]] / dt)), F1=o['F1'], proj=o['proj'], half=o['half'], mom=o['mom'], momp=o['momp'], up=o['up'], dJ=o['dJ'], Jmin=o['Jmin'], gap=o['gap'], **k)))
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'grid':
        for N in map(int, a[2].split(',')):
            for r in map(float, a[3].split(',')):
                for c in map(float, a[4].split(',')):
                    for ru in a[5]: row(a[1], N, r, c, ru)
    if a[0] == 'dens':
        for pq in (1, 2, 4, 8, 16): row(a[1], int(a[2]), float(a[3]), .25, 'P', pq=pq)
    if a[0] == 'free':   # transport alone, no stress: do re-made points raise the energy, fixed points never
        for N in (32, 64):
            for ru in 'PRC':
                o = run(a[1], N, float(a[2]), .25 / N, .25, ru, free_=1); P(json.dumps(dict(ctl='free', case=a[1], N=N, ratio=float(a[2]), rule=ru, stop=o['stop'], steps=int(round(.25 * N / .25)), Tn=int(o['Tn']), Tup=o['Tup'], T=o['T'], proj=o['proj'], F1=o['F1'], dJ=o.get('dJ'))))
    if a[0] == 'mass':
        for s in range(20):
            o = run(a[1], int(a[2]), 2., .25 / int(a[2]), .1, 'P', dm=1e-6, seed=s); q = run(a[1], int(a[2]), 2., .25 / int(a[2]), .1, 'P'); P(json.dumps(dict(ctl='mass', case=a[1], N=int(a[2]), seed=s, planted=o['momp'], clean=q['momp'])))
