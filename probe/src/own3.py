"""own3.py SCENE POINT dt=.05 th=.875 mm=2 [order=1 T= f= file= fault=1]: the second code (other elements, mesh moved by a smooth map) with several solves a step. th=0: plain (order=1) or the two-step rule (order=2) -> out/*.json"""
import sys, json, os, time, resource, numpy as np, own, scene10 as sc
_mv = own.Mesh.move
def move(m, D):                                        # a long way is gone in several smaller mesh moves when one would turn a cell over
    X0 = m.X
    for k in (1, 4, 16, 64):
        m.X = X0
        for i in range(k): m.X = m.X+_mv(m, D/k)
        X1 = m.X; m.X = X0
        if m.quality(X1).min() > .2*m.quality(X0).min() and m.geo(X1)[2].min() > 0: break
    return X1-X0
own.Mesh.move = move
def main(a):
    o = dict(v.split('=', 1) for v in a[2:]); tag = '-'.join(a).replace('=', '').replace('/', '_'); d = dict(json.load(open(o.pop('file', 'open.json')))[a[0]], name=a[0]); rho = d['rho'][a[1]]; dt = eval(o.pop('dt')); th = float(o.pop('th', .875)); mm = int(o.pop('mm', 2)); od = int(o.pop('order', 1)); fault = int(o.pop('fault', 0)); hard = a[1] == 'HARD'; T = float(o.pop('T', d['T']))
    geo = dict(f=float(o.pop('f', 1)), lay=.01 if hard else .02, hc=.0008 if hard else .0015, film=.3, g=.25, hmax=.35); assert not o, o
    s = own.Run(d, rho, dt, geo, None, 1., qmin=.45, order=od); R = []; os.makedirs('out', exist_ok=True); t0 = time.time(); nm = mm if th else 0
    for k in range(int(round(T/dt))):
        ts = k*dt; J = 0.; P = []
        for j in range(nm):
            h = th*dt/nm; s.t = ts+j*h; s.dt = h if fault else h/2; r = s.step(); s.u = 2*s.u-s.um; s.V = 2*s.V-s.Vm       # um, Vm: the part's start, on the mesh now in use
            if not fault: q1 = np.array(s.pose(ts+(j+1)*h), float).reshape(-1, 3); s.X = s.m.X = s.X+s.m.move(s.skin(s.X, s.q, q1)); s.q = q1
            s.qm, s.Vm, s.um, s.dm = s.q.copy(), s.V.copy(), s.u.copy(), 0*s.X; P.append((r['t'], r['F'])); J = J+h*np.array(r['F'])
        if nm: s.t = ts+th*dt
        s.dt = (1-th)*dt if nm else dt; r = s.step(); J = J+s.dt*np.array(r['F']); P.append((r['t'], r['F'])); s.t = ts+dt
        if nm: s.qm, s.Vm, s.um, s.dm = s.q.copy(), s.V.copy(), s.u.copy(), 0*s.X
        R.append(dict(t=ts+dt, F=np.ravel(r['F']).tolist(), push=np.ravel(J/dt).tolist(), parts=P, E=r['E'], reb=s.reb))
        if k < 2 or k % 5 == 4: print(tag, k+1, '%.4f' % (ts+dt), np.round(r['F'], 3).tolist(), 'n', r['n'], 'reb', s.reb, 'sec %.0f GB %.2f' % (time.time()-t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True); json.dump(dict(scene=a[0], point=a[1], step=dt, R=R), open('out/%s.json' % tag, 'w'))
    json.dump(dict(scene=a[0], point=a[1], step=dt, R=R), open('out/%s.json' % tag, 'w')); print(tag, 'DONE', len(R), 'sec %.0f' % (time.time()-t0), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
