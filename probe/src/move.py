"""move.py OUT I STEP...: a shell with a square hole in its roof; a lid comes down on the hole, stays and is lifted again while a rod is pushed in through the side. Closed between two known times.
At each step (start pose) the check is asked for the velocities of that step. STEP: a number of the step counted from the closing (cN) or the opening (oN), or an offset in time (c+1e-7)."""
import json, os, sys, time, warnings
import numpy as np
import build
from one import make
from truth import rooms as flood
warnings.simplefilter('ignore')


def scene(i, D0=.05):
    r = np.random.default_rng((31, i))
    R = build.turn(r)
    a, t = r.uniform(.6, 1., 3), .35
    P = build.plates(a, t, D0, skip=((2, 1),))
    q = .4 * a[:2].min()
    z = a[2] + t / 2
    roof = []
    for k in (0, 1):
        for s in (-1, 1):
            lo, hi = sorted([s * q, s * (a[k] + D0)])
            c, h = np.array([0, 0, z]), np.array([a[0] + D0, a[1] + D0, t / 2])
            c[k], h[k] = .5 * (lo + hi), .5 * (hi - lo)
            roof.append(['box', c, h, np.eye(3)])
    gate = np.array([1.5 * q, 1.4 * q, .2])
    dt = .02
    tc = .3 + r.random() * dt                                       # the lid touches the roof; speed 1 down, .05 into it, then at rest
    to = tc + .3 + r.random() * dt
    gap = lambda T: max(tc - T, T - to, -.05)
    lidv = lambda T: -1. if T < tc + .05 else 1. if T >= to - .05 else 0.
    rho, vr = .2, .5
    M = lambda v: R @ np.asarray(v, float)

    def at(T):
        rod = ['cap', np.array([0, -a[1] + .1 + .1 * T, 0]), np.array([0, -a[1] - 2.5 + .1 * T, 0]), rho]
        B = [[['box', *v, np.eye(3)] for v in P.values()] + roof, [['box', np.array([0, 0, a[2] + t + gap(T) * (D0 / .05 if gap(T) < 0 else 1) + .2]), gate, np.eye(3)]], [rod]]
        pl = lambda p: ('cap', M(p[1]), M(p[2]), p[3]) if p[0] == 'cap' else (p[0], M(p[1]), p[2], R @ p[3])
        return dict(name='lid', vessel=('ell', np.zeros(3), np.full(3, 7.), np.eye(3)), bodies=[[pl(p) for p in b] for b in B], centre=[np.zeros(3)] * 3, length=[1.] * 3, seeds=[M([.7 * a[0], .7 * a[1], -.7 * a[2]])], mid=np.zeros(3), half=a.max() + t + .1, through=False)

    def vel(T):
        v = np.zeros((18, 1))
        v[6:9, 0], v[12:15, 0] = M([0, 0, lidv(T)]), M([0, .1, 0])
        return v
    return at, vel, tc, to, dt, np.pi * rho**2 * .1, 8 * a.prod()


if __name__ == '__main__':
    import rooms
    os.makedirs(sys.argv[1], exist_ok=True)
    i = int(sys.argv[2])
    at, vel, tc, to, dt, rate, room = scene(i, .05)
    a2 = scene(i, .15)
    f = [flood(a2[0](x), 200)[0] for x in (.5 * (tc + to), tc - .25, to + .25)]
    own = float((f[0]['net'].ravel() @ vel(.5 * (tc + to)))[0])
    print('own: closed in the middle', f[0]['sealed'], 'open before and after', not f[1]['sealed'], not f[2]['sealed'], 'net own %.5f closed form %.5f' % (own, rate), flush=True)
    for q in sys.argv[3:]:
        T0 = tc if q[0] == 'c' else to
        k = np.ceil(T0 / dt)                                        # first step whose start lies past the event
        T = at_ = T0 + float(q[1:]) if 'e' in q else (k + int(q[1:])) * dt
        s = time.process_time()
        o = dict(i=i, step=q, t=T, tc=tc, to=to, dt=dt, closed=bool(tc < T < to), closed_in_step=float(max(0, min(T + dt, to) - max(T, tc))), rate=rate, room=room, own=own)
        try:
            R = rooms.Rooms(*make(at(T)))
            N, E, b, _ = R.judge(vel(at_))
            o.update(rooms=R.nr, refused=bool(b.any()), net=N.ravel().tolist())
        except Exception as x:
            o['fail'] = str(x)
        o['seconds'] = time.process_time() - s
        json.dump(o, open('%s/move_%d_%s.json' % (sys.argv[1], i, q), 'w'))
        print(q, 'from closing %.2e opening %.2e' % (T - tc, T - to), 'closed', o['closed'], 'share of the step closed %.2f' % (o['closed_in_step'] / dt), 'rooms', o.get('rooms'), 'refused', o.get('refused'), 'net', o.get('net'), o.get('fail', '')[:90], '%.0f s' % o['seconds'], flush=True)
