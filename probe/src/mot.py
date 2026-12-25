"""one birth in motion: from rest, constant velocity, a birth at a chosen event; force, twin, misfit per step.
args: seed body which form dt out [T=0.03 phase=0.37 speed=5 after=6 rho=1 mu=1]   which = index among isolated births (h0, h1.. = beside a hanging face)"""
import sys, json, time, numpy as np
from bf import *
from audit import BOD, events


def setup(seed, bname):
    rg = np.random.default_rng(seed)
    me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)])
    ang, off = BOD[bname]; body = (ang + rg.random() * 2 * np.pi, off * (0.9 + 0.2 * rg.random()))
    c0 = np.array([7.4, 6.4]) + rg.random(2); th = rg.random() * 2 * np.pi; dr = np.array([np.cos(th), np.sin(th)])
    return me, body, c0, dr


def births(me, body, c0, dr, L=1.0, gap=0.02):
    ev = events(me, body, c0, dr, L); out = []
    for k, (s, kd, ob) in enumerate(ev):
        if kd != 'uncover':
            continue
        g = min([abs(s - e[0]) for j, e in enumerate(ev) if j != k] + [1.0])
        if g < gap:
            continue
        a, b = (Pose(me, [polybody(c0 + (s + d) * dr, *body)]).wet for d in (-1e-6, 1e-6))
        n = np.where(b & ~a)[0]
        if len(n):
            out.append((s, g, [int(i) for i in n], any(me.faces[f][6] for i in n for f, _ in me.cf[i])))
    return out


def misfit(F):
    F = np.asarray(F); m = np.zeros_like(F)
    m[2:-2] = F[2:-2] - (-F[:-4] + 4 * F[1:-3] + 4 * F[3:-1] - F[4:]) / 6
    return m


def main(argv):
    seed, bname, which, form, dt, out = int(argv[0]), argv[1], argv[2], argv[3], float(argv[4]), argv[5]
    kw = dict(a.split('=') for a in argv[6:])
    T, ph, sp_, after = float(kw.get('T', 0.03)), float(kw.get('phase', 0.37)), float(kw.get('speed', 5)), int(kw.get('after', 6))
    me, body, c0, dr = setup(seed, bname)
    bl = births(me, body, c0, dr)
    s, g, n, hang = [b for b in bl if b[3]][int(which[1:])] if which[0] == 'h' else [b for b in bl if not b[3]][int(which)]
    dm = 0.000125
    tb = 0.0                                                     # time of the birth; the step ends at tb + ph*dm at every dt
    m = Motion(me, body, c0 + s * dr, sp_ * dr, float(kw.get('rho', 1)), float(kw.get('mu', 1)), form)
    N = int(round(T / dt)); t0 = tb + ph * dm - N * dt
    tt = time.time()
    R = m.run(t0, dt, N + after)
    F = np.array([r['F'] for r in R]); mf = misfit(F); fn = np.linalg.norm(F, axis=1); mn = np.linalg.norm(mf, axis=1)
    for r, q in zip(R, mf): r['mis'] = q.tolist()
    b = N - 1
    tw = np.linalg.norm(np.array(R[b]['F']) - np.array(R[b]['Ftwin'])) if 'Ftwin' in R[b] else np.nan
    json.dump(dict(args=argv, s=s, gap=g, born=n, hang=bool(hang), N=N, dt=dt, form=form, F=float(fn[b]), mis=mn[b - 2:b + 4].tolist(), twin=float(tw), dvM=R[b].get('dvM'), sec=time.time() - tt, rec=R), open(out, 'w'))
    qs = np.median(mn[N // 2:b - 3]) if b - 3 > N // 2 else np.nan
    print('%d %s %s %-5s dt %.6f hang %d gap %.3f born %s area %s F %.4f mis/F %s twin/F %.2e dv %.2e quiet %.1e res %.0e sec %.0f' % (seed, bname, which, form, dt, hang, g, n,
          ['%.1e' % a for _, a in R[b]['births']], fn[b], ' '.join('%.1e' % (x / fn[b]) for x in mn[b - 2:b + 4]), tw / fn[b], R[b].get('dvM') or 0, qs / fn[b], max(r['res'] for r in R), time.time() - tt), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
