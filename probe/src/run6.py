"""python run.py OUT.json key=value ...: one disc on a wall or two discs, pushed together, let go, pushed along, or thrown"""
import sys, json, time, numpy as np
import con, film1 as f1, law as La
from con import *
DEF = dict(f1.DEF, kind='wall', R2=0., G2=0., Hs=5., Hbmax=.1, grow=.2, Hmax=.12, half_=1.3, rho=0., th=1., tol=1e-8, itmax=60, acc=5, m=2, side=0., sidet=0., vn=0., vt=0., muf=0., ktr=0., film=1, steps=100000, budget=3000., log=0, elog=1, inert=1e-8, dtabs=0., ang=0., q=0, swap=0, lat=0, kap=4., rot=0., ox=.37, oy=.21, guide=1e3, clamp=0, sym=1)
def args(a):
    o = dict(DEF)
    for q in a: k, v = q.split('='); o[k] = v if isinstance(o[k], str) else type(o[k])(float(v))
    return o
def build(o):
    b, P, pm, dep, s, p0, ts = f1.par(o); R = o['R']; two = o['kind'] == 'two'; lam = 2 * o['G'] * o['nu'] / (1 - 2 * o['nu']); rho = o['rho'] or o['inert'] * P * ts ** 2 / (s * np.pi * R * R); Hc = min(o['Hs'] * s, o['Hbmax'] * b); mk = lambda R, G, at, ang: Body(R, at, Hc, o['half_'] * b, o['grow'], o['Hmax'] * R, rho, G, 2 * G * o['nu'] / (1 - 2 * o['nu']), ang)
    if not two: B = [mk(R, o['G'], (0, o['g0d'] * dep), o['ang'])]; W = World(B, o['mu'] * o['film'], o['tol'], o['itmax'], o['acc'], o['th']); W.pairs = [Pair(W, 0, (np.zeros(2), np.array([0., 1.])), p0, s, o['reach'], m=o['m'], muf=o['muf'], kt=o['ktr'] * p0 / s)]
    else:
        R2 = o['R2'] or R; G2 = o['G2'] or o['G']; B = [mk(R, o['G'], (0, o['g0d'] * dep), 0.), mk(R2, G2, (0, -2 * R2), np.pi)]; W = World(B, o['mu'] * o['film'], o['tol'], o['itmax'], o['acc'], o['th']); a, c = (1, 0) if o['swap'] else (0, 1); sy = .5 if o['sym'] else 1.; W.pairs = [Pair(W, i, j, sy * p0, s, o['reach'], m=o['m'], muf=o['muf'], kt=sy * o['ktr'] * p0 / s) for i, j in ((a, c), (c, a))[:2 if o['sym'] else 1]]          # the law read half on each face: no first and second body
        if o['sym']: W.pairs[1].hasfilm = False
    if two and o['guide']:                                      # two free discs pressed together turn over as one: a drag on single inner nodes holds the lower one's centre and turning, and the upper one's centre sideways
        c = o['guide'] * P * ts / s
        for i, at, ax in ((1, (0, 0), (0, 1)), (1, (0, -.5), (0,)), (0, (0, 0), () if o['side'] else (0,))):
            D = W.B[i]; j = int(np.argmin(((D.S.X[:D.F[:, 0].max() * 0 + D.N] - np.array(at) * D.R) ** 2).sum(1))) + W.o[i]
            for a in ax: W.guide[2 * j + a] = c
    if not o['law']:
        for q in W.pairs: q.p0 *= 1e-30
    return W, dict(b=b, P=P, pm=pm, dep=dep, s=s, p0=p0, ts=ts, rho=rho)
def main(out, o):
    t0 = time.time(); W, I = build(o); p = W.pairs[0]; P, ts, s, b, R = I['P'], I['ts'], I['s'], I['b'], o['R']; N = W.N; two = len(W.B) == 2; n = np.array([0., 1.])
    if o['lat']: import lat; lat.attach(W, o, I)
    wt = [np.repeat(B.S.w / B.S.mass, 2) for B in W.B]; ey = lambda i: wt[i] * np.tile([0, 1.], W.B[i].N); ex = lambda i: wt[i] * np.tile([1., 0], W.B[i].N)
    def load(f, h):                                                                          # weights a node, no turning about the centre; side push along the face at the wall: moment about the lowest point zero
        v = -f * ey(0)
        if h: m = W.B[0].S.w / W.B[0].S.mass; y = W.B[0].x0[:, 1] - W.B[0].x0[:, 1].min(); c = (m @ y) / (m @ (y * (y - R))); q = m * (1 - c * (y - R)); q = q / q.sum(); v = v + h * np.stack([q, 0 * q], 1).ravel()
        return np.concatenate([v, f * ey(1) - (h * ex(1) if h else 0)]) if two else v
    if o['vn'] or o['vt']: W.v[:] = np.concatenate([np.tile([o['vt'] * (-1) ** i, -o['vn'] * (-1) ** i], B.N) for i, B in enumerate(W.B)])
    if o['clamp'] == 2:                                     # test: sideways motion and rolling held, sinking free
        for a in (-.5, .5): j = int(np.argmin(((W.B[0].S.X - [0, a * R]) ** 2).sum(1))); W.guide[2 * j] = o['guide'] * P * ts / s
    dt = o['dtabs'] or o['dt0'] * ts; log = []; done = 0; stop = 'end'; w = p.w; Ptot = 0.; L0 = None; print({k: float('%.5g' % v) for k, v in I.items()}, 'nodes', N, 'faces', p.ne, flush=True)
    for k in range(int(o['steps'])):
        if k and not o['dtabs']:
            ev = o['release'] or (o['sidet'] if o['side'] else 0.); nt = ev if ev > W.t / ts + 1e-12 else 0.; dt = min(dt * o['grow_t'], (o['dtev'] if done else o['dtmax']) * ts)
            if ev and not done and W.t / ts >= ev - 1e-12: dt = o['dt0'] * ts; done = 1
            elif nt and W.t + dt > nt * ts * (1 - 1e-9): dt = nt * ts - W.t
        T = W.t + dt; f = P if not o['release'] or T <= o['release'] * ts * (1 + 1e-12) else -o['pull'] * P; h = o['side'] * P if o['side'] and T > o['sidet'] * ts * (1 + 1e-12) else 0.; f = f * (1 - o['q']); W.push = load(f, h)
        if o['clamp'] == 1 and h:                                                                  # hold tests: the disc is kept from rolling (drag on the upright motion of two inner nodes)
            for a in (-.5, .5): j = int(np.argmin(((W.B[0].S.X - [a * R, 0]) ** 2).sum(1))); W.guide[2 * j + 1] = o['guide'] * P * ts / s
        sa = lambda z: z[:2 * W.o[1]].reshape(-1, 2).sum(0); mom0 = sa(W.M @ W.v)
        try: e, dE = W.step(dt)
        except (Stop, RuntimeError, np.linalg.LinAlgError, AssertionError) as z: stop = repr(z)[:90]; print('last passes', ['%.1e' % q for q in getattr(W, 'hist', [])], flush=True); break
        g, d, *_ = p.look(W.x); pr = p.pr(g); F1 = float(w @ pr); F = F1 + sum(float(q.w @ q.pr(q.look(W.x)[0])) for q in W.pairs[1:]); mom1 = sa(W.M @ W.v); Fc = sum(c[0].T @ f_ for c, f_ in zip(W.C, W.F)); Ff = -((W.Rm - sp.diags(W.guide)) @ W.V); o2 = 2 * W.o[1]; sm = lambda z: z.reshape(-1, 2).sum(0); xq = np.einsum('nk,nk->n', p.Na, W.x[p.Ia][:, :, 0]); xc = float(w @ (pr * xq) / F1) if F else 0.; i0 = int(np.argmin(abs(xq - xc) + 1e9 * (g > 5 * g.min() + s))); r = dict(t=W.t / ts, dt=dt / ts, share=F / P, film=float(sm(Ff[:o2])[1]) / P, law=float(sm(Fc[:o2])[1]) / P, bal=float(abs(sa(Ff - W.Fr - W.guide * W.V + Fc + W.push) - (mom1 - mom0) / dt).max()) / P, gc=float(g[i0] / s), gmin=float(g.min() / s), it=W.it, nin=W.nin, dE=dE, loss=W.loss, e=e.tolist(), beff=2 * np.sqrt(float(w @ (pr * (xq - xc) ** 2)) / F1) / b - 1 if F > 1e-200 else 0., pk=float(pr.max() / I['pm'] * (2 if two and o['sym'] else 1)), hist=[float('%.1e' % q) for q in W.hist])
        r['act'] = float(max(abs(sm(Fc)).max(), abs(sm(Ff)).max()) / P) if two else 0.; tor = lambda z: float((W.x[:, 0] * z.reshape(-1, 2)[:, 1] - W.x[:, 1] * z.reshape(-1, 2)[:, 0]).sum()); r['tor'] = [tor(Fc) / P / R, tor(Ff) / P / R]
        V = W.V.reshape(-1, 2)[:W.o[1]]; m = W.B[0].S.w / W.B[0].S.mass; X = W.x[:W.o[1]] - .5 * dt * V; cx = m @ X; cv = m @ V; q = X - cx; r['U'] = float(cv[0]); r['Vy'] = float(cv[1]); r['Om'] = float(m @ (q[:, 0] * V[:, 1] - q[:, 1] * V[:, 0]) / (m @ (q ** 2).sum(1))); r['y'] = float(m @ W.x[:W.o[1], 1]); r['xc'] = float(m @ W.x[:W.o[1], 0]); r['z'] = float(abs(p.z).max()); r['zf'] = float(w @ (p.kt * p.z)) / P; r['jm'] = min(B.S.jall(W.y(W.x, i)) for i, B in enumerate(W.B)); log.append(r)
        if o['log']: print('%d t %.4f share %.4f film %.4f bal %.0e gc %.3f gmin %.3f it %d nin %d dE %+.1e loss %.1e E %s act %.0e %.0fs' % (k, r['t'], r['share'], r['film'], r['bal'], r['gc'], r['gmin'], W.it, W.nin, dE, W.loss, ' '.join('%.2e' % q for q in e), r['act'], time.time() - t0), flush=True)
        if (not o['dtabs'] and T > o['tend'] * ts * (1 - 1e-9) and not o['release']) or (done and o['release'] and r['gmin'] > o['gopen']): break
        if time.time() - t0 > o['budget']: stop = 'time'; break
    T = np.array([a['t'] for a in log]); tt = {}
    for a in (.5, .9, .99):
        Y = [r['share'] for r in log]; tt[str(a)] = next((float(T[j - 1] + (T[j] - T[j - 1]) * (a - Y[j - 1]) / (Y[j] - Y[j - 1])) for j in range(1, len(T)) if Y[j] >= a > Y[j - 1]), None)
    r = dict(times=tt, stop=stop, steps=len(log), minpiv=float(W.minpiv), nfac=W.nfac, info=I, opt=o, N=N, hist=log); json.dump(r, open(out, 'w')); l = log[-1] if log else {}
    if o['lat']: print('lattice', {k: v for k, v in W.lat.items() if k != 'tr'})
    E = [a['e'] for a in log]; print('DONE', out, stop, 'steps', len(log), 'times', tt, 'bal %.1e' % max([a['bal'] for a in log] or [0]), 'rise %.1e of %.1e' % (max([a['dE'] for a in log] or [0]), max([abs(np.array(e)).max() for e in E] or [0])), 'passes %.1f max %d' % (np.mean([a['it'] for a in log]), max(a['it'] for a in log)) if log else '', 'solves %d' % W.nfac, 'minpiv %.1e' % W.minpiv, 'act %.0e' % max([a['act'] for a in log] or [0]), {k: l.get(k) for k in ('gc', 'gmin', 'beff', 'pk', 'share', 'U', 'Om')}, '%.0fs' % (time.time() - t0), flush=True)
if __name__ == '__main__': main(sys.argv[1], args(sys.argv[2:]))
