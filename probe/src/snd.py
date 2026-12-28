"""python snd.py SEED STEPS_PER_WAVE [h] [euler]: a pulse meets a LAYER of another stuff (its own sound speed too) lying across a turned strip: echo of both faces, all bounces. Exact answer in one dimension. Own march on the frozen core and the law file sound.py"""
import sys, time, math, numpy as np, core, kit
from core import Field
from core.solve import Answer
from laws.sound import Squeeze, Rush
t0 = time.time(); seed, per = int(sys.argv[1]), int(sys.argv[2]); h = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3][0] in '.01' else 1.; euler = 'euler' in sys.argv; g = np.random.default_rng(seed); Z2 = float(np.exp(g.uniform(np.log(1.1), np.log(5)))); c2 = float(g.uniform(.8, 2.)); wide = float(g.uniform(5, 9)); tilt = float(g.uniform(.1, .7)); K, D = [1., Z2*c2], [1., Z2/c2]; wave = 10/min(1., c2); L, B = 42., 3.; x1 = 20.+float(g.uniform(0, 1)); x2 = x1+wide; shift = g.uniform(0, 1, 2); T = lambda P: kit.turn(P, tilt)+shift; ax = np.array([math.cos(tilt), math.sin(tilt)]); room = T([[0, 0], [L, 0], [L, B], [0, B]]); layer = T([[x1, 0], [x2, 0], [x2, B], [x1, B]]); step = wave/per/max(1., c2)
S0 = 2.; pulse = lambda s: np.where((s > 0) & (s < 1), .5*(1-np.cos(2*np.pi*s)), 0.); f = lambda y: pulse((y-S0)/wave); Rr = (Z2-1)/(Z2+1); t12, t21 = 2*Z2/(Z2+1), 2/(Z2+1)
def exact(s, t):
    w = wide/c2; o = np.where(s < x1, f(s-t)+Rr*f(2*x1-s-t), 0.); a, b = (s-x1)/c2, (wide-(s-x1))/c2
    for k in range(12): q = Rr**(2*k); o = o+np.where(s < x1, -t12*Rr*t21*q*f(2*x1-s+2*(k+1)*w-t), np.where(s < x2, t12*q*f(x1+a+2*k*w-t)-t12*Rr*q*f(x1+w+b+2*k*w-t), t12*t21*q*f(s-wide+w+2*k*w-t)))
    return o
laws = [[Squeeze(k), Rush(d)] for k, d in zip(K, D)]; s = core.Space(dict(room=room, polys=[layer], laws=laws, fields=[Field('p', 'plain', ('start',))], rate=1/step), h); s.build(); s.now = s.K; an = Answer(s, np.zeros((s.N, 1)), np.zeros((s.N, 1)), {}); M = sum(an.rows(l) for q in laws for l in q[:1]); A = sum(an.rows(l) for q in laws for l in q[1:])*4/step**2
def fit(u):
    b = np.zeros(s.N)
    for r in (0, 1):
        X, W = s.points(r)
        for p, C in s.cells(X, r): ix, v, _ = C['p']; b[ix] += v.T@(W[p]*u((X[p]-shift)@ax))/K[r]
    return s.factor(M)(b[:, None], np.zeros(s.N), np.zeros(1))[:, 0]
def cum(y): y = np.clip((y-S0)/wave, 0, 1); return wave*(.5-.5*(y-np.sin(2*np.pi*y)/(2*np.pi)))
p, q = fit(f), fit(cum); tot = M+(step**2/4 if not euler else step**2)*A; more = 1e-10*np.diag(tot); tot = tot+np.diag(more); go = s.factor(tot); M = M+np.diag(more+s.helper*np.diag(tot)); z0 = np.zeros(s.N); En = []; far = 2*wide/c2; n = int(min(x1-S0-1.+x1-8., (x1-S0-wave)+wave+far+3.)/step); n = int((x1-S0+8.)/step)
xs = np.linspace(.3, L-.3, 300); ys = np.array([.3, 1.4, 2.7]); X = T(np.stack(np.meshgrid(xs, ys, indexing='ij'), 2).reshape(-1, 2)); worst = []
def look(p, t): an.Z = p[:, None]; y = an.value('p', X)[0].reshape(300, 3); return y, exact(xs, t)
for i in range(n+1):
    En.append(.5*(p@(M@p)+q@(A@q)))
    if i % max(1, n//12) == 0 or i == n: y, e = look(p, i*step); worst.append([i*step, 100*abs(y-e[:, None]).max(), 100*np.ptp(y, axis=1).max(), 100*abs(y[xs < S0-1+i*step*0]).max() if i*step > wave+2 and i*step < 2*x1-S0-wave-3 else 0.])
    if i == n: break
    if euler: p = go((M@p-step*(A@q))[:, None], z0, np.zeros(1))[:, 0]; q = q+step*p
    else: u = go((M@p-step/2*(A@q))[:, None], z0, np.zeros(1))[:, 0]; p, q = 2*u-p, q+step*u
t = n*step; y, e = look(p, t); m = xs < x1-.5; e0 = f(xs-t); echo = (e-e0)[m]; got = (y.mean(1)-e0)[m]; amp = (got@echo)/(echo@echo); En = np.array(En); worst = np.array(worst)
kit.say(dict(seed=seed, h=h, per=per, euler=euler, Z=Z2, c2=c2, layer=wide, tilt=tilt, N=s.N, steps=n, single_face_echo=Rr, echo_size=float(abs(echo).max()), echo_err_of_itself_pct=100*(amp-1), echo_shape_pct_of_pulse=100*float(abs(got-echo).max()), front_share_at_end=float(abs(e0[m]).max()), through_pct=kit.r3(100*abs(y.mean(1)-e)[xs > x2+.5].max()), worst_point_pct=float(worst[:, 1].max()), across_pct=float(worst[:, 2].max()), energy_drift=float(abs(En/En[0]-1).max()), sec=round(time.time()-t0, 1)))
