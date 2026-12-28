"""disc (d=2) or ball (d=3), radius 1, set moving suddenly at speed 1 in endless fluid at rest, density 1, seen from the body.
Vorticity in angular modes x log radius; no-slip as an integral condition per mode; force from wall friction and one volume sum.
s=1 full equations, s=0 without self-carrying (s=0 force = 2 x friction for the disc, 1.5 x for the ball, exact),
rule=1: old flow left standing, body speed where the body was, one implicit step of size dt.
python ball.py OUT key=value"""
import sys, json, time, numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq
from scipy.special import lpmv, eval_legendre
a = dict(d='2', Re='20', s='1', rule='0', dt='.01', T='20', nr='200', nk='48', L='4.0', first='0', out='40')
for z in sys.argv[2:]: k, v = z.split('='); a[k] = v
Re, s, dt, T, L, first = (float(a[k]) for k in ('Re', 's', 'dt', 'T', 'L', 'first')); rule = a['rule'] == '1'; d, nr, K = int(a['d']), int(a['nr']), int(a['nk'])
nu = 2/Re; k = np.arange(1, K+1); kk = k[:, None]; n1 = nr+1; e = d-2       # e = 0 disc, 1 ball
d0 = first or min(L/nr, max(np.sqrt(nu*min(dt, 1.))/6, .0003))
b = brentq(lambda b: L*np.expm1(b/nr)/np.expm1(b)-d0, 1e-6, 40) if d0 < L/nr*.999 else 1e-6
xi = L*np.expm1(b*np.arange(n1)/nr)/np.expm1(b); r = np.exp(xi); h = np.diff(xi)
def basis(th):    # w-modes, their slope, the modes of the radial speed
    if d == 2: return np.sin(np.outer(th, k)), np.cos(np.outer(th, k))*k, np.cos(np.outer(th, k))*k
    c, sn = np.cos(th), np.sin(th); P1 = np.stack([-lpmv(1, n, c) for n in k], 1); P0 = np.stack([eval_legendre(n, c) for n in k], 1); si = np.where(abs(sn) < 1e-12, 1, sn)
    lam = k*(k+1); dP = lam*P0-P1*(c/si)[:, None]; dP[abs(sn) < 1e-12] = (lam*P0/2)[abs(sn) < 1e-12]; return P1, dP, lam*P0
if d == 2: N = 3*K//2+1; th = np.pi*np.arange(1, N)/N; ws = np.full(N-1, 2*np.pi/N); B, dB, Br = basis(th); to = 2/N*B.T
else: c, g = np.polynomial.legendre.leggauss(3*K//2+2); th = np.arccos(c); ws = 2*np.pi*g; B, dB, Br = basis(th); to = (B*g[:, None]).T*((2*k+1)/(2.*k*(k+1)))[:, None]
sn, cs = np.sin(th), np.cos(th); N = 2*K                                     # ws: surface weights, whole body
D1 = np.zeros((n1, n1)); D2 = np.zeros((n1, n1))
for i in range(1, nr): p, q = h[i-1], h[i]; D1[i, i-1:i+2] = [-q/(p*(p+q)), (q-p)/(p*q), p/(q*(p+q))]; D2[i, i-1:i+2] = [2/(p*(p+q)), -2/(p*q), 2/(q*(p+q))]
p, q = h[0], h[1]; D1[0, :3] = [-(2*p+q)/(p*(p+q)), (p+q)/(p*q), -p/(q*(p+q))]
def wts(m): x = m[:, None]*h; Q = np.exp(-x); C0 = np.where(x < 1e-3, h*(.5-x/6), (1-(1-Q)/np.maximum(x, 1e-300))/m[:, None]); return Q, C0, (1-Q)/m[:, None]-C0
Qo, O0, O1 = wts(k*1.); Qi, J0, J1 = wts(k+1.*e)
G = np.zeros((K, n1)); ac = np.cumprod(np.hstack([np.ones((K, 1)), Qo]), 1); G[:, :-1] += ac[:, :-1]*O0; G[:, 1:] += ac[:, :-1]*O1; G *= r*r
tgt = np.zeros(K); tgt[0] = -2. if d == 2 else -1.5
def helm(c):
    Gs = np.zeros((K, n1, n1)); W = np.zeros((K, n1))
    for m in range(K): A = c*np.eye(n1)-nu*(D2+e*D1-k[m]*(k[m]+e)*np.eye(n1))/r[:, None]**2; A[0] = 0; A[0, 0] = 1; A[-1] = 0; A[-1, -1] = 1; I = np.linalg.inv(A); W[m] = I[:, 0]; I[:, 0] = 0; I[:, -1] = 0; Gs[m] = I
    return Gs, W, np.einsum('mi,mi->m', G, W)
def solve(H, f): w = np.einsum('mij,mj->mi', H[0], f); return w+((tgt-np.einsum('mi,mi->m', G, w))/H[2])[:, None]*H[1]
def speed(w, B, Br):
    f = w*(r*r); I1 = np.zeros((K, n1)); I2 = np.zeros((K, n1))
    for i in range(nr): I1[:, i+1] = Qi[:, i]*I1[:, i]+J0[:, i]*f[:, i+1]+J1[:, i]*f[:, i]
    for i in range(nr-1, -1, -1): I2[:, i] = Qo[:, i]*I2[:, i+1]+O0[:, i]*f[:, i]+O1[:, i]*f[:, i+1]
    m = 2*kk+e; A = (I1+I2)/m; R = (kk*I2-(kk+e)*I1)/m; q = 1. if d == 2 else .5; A[0] += q*r; R[0] += q*r; return Br@A/r, -(B@(R+e*A))/r
def conv(w):      # -(change of vorticity by carrying), modes; and the volume part of the force
    wr = (D1@w.T).T; wr[:, -1] = 0; Wg = B@w; WR = B@wr/r; WT = dB@w/r
    if s: ur, ut = speed(w, B, Br)
    else: ur = cs[:, None]*np.ones(n1); ut = -sn[:, None]*np.ones(n1)
    X = -(ur*WR+ut*WT)
    if d == 3 and s: X += Wg*(ur+ut*(cs/sn)[:, None])/r
    I = Wg*(-ut*cs[:, None]+ur*sn[:, None]/(1+e))/r**(2+e)*r**(d-1)*r         # last r: dr = r dxi
    return to@X, -float(ws@(I[:, :-1]+I[:, 1:])@h/2) if s else 0.
def fric(w): return -nu*float(ws@((B@w[:, 0])*sn))
def shift(w):     # old flow at the new points (stream runs along +x, so look back by dt)
    tt = np.pi*np.arange(N+1)/N; ur, ut = speed(w, Bu, Bru); Wg = Bu@w; g = lambda A, o: map_coordinates(np.vstack([o*A[3:0:-1], A, o*A[-2:-5:-1]]), co, order=3, mode='nearest')
    vx = g(ur, 1.); vt = g(ut, -1.); vr = np.where(inside, 0, (vx*np.cos(tho)-vt*np.sin(tho))*cs[:, None]+(vx*np.sin(tho)+vt*np.cos(tho))*sn[:, None])
    return to@np.where(inside, 0, g(Wg, -1.)), float(ws@(cs*vr[:, 0]))/(1+e)/dt
if rule:
    Bu, _, Bru = basis(np.pi*np.arange(N+1)/N); X, Y = r*cs[:, None]-dt, r*sn[:, None]; ro = np.hypot(X, Y); tho = np.arctan2(Y, X); inside = ro < 1; co = np.array([tho/np.pi*N+3, np.minimum(np.log1p(np.log(np.maximum(ro, 1))*np.expm1(b)/L)/b*nr, nr)])
H1 = helm(1/dt); t0 = time.time(); w = solve(H1, np.zeros((K, n1))); rows = []; n = int(round(T/dt)); ev = max(1, n//int(a['out'])); m = 2. if d == 2 else 1.5
if not rule: H = helm(1.5/dt); wo = w*0; No = w*0; Nn, V = conv(w)
for i in range(2, n+1):
    t = i*dt
    if rule: f, V = shift(w); w = solve(H1, f/dt)
    else: f = (2*w-.5*wo)/dt+2*Nn-No; wo = w; w = solve(H, f); No = Nn; Nn, V = conv(w)
    if not np.isfinite(w[0, 0]): print('blew up', t); break
    F = fric(w)
    if i % ev == 0 or i == n or (t < 4.01 and abs(t*5-round(t*5)) < 1e-9): rows.append([t, m*F+V, F])
A = 1. if d == 2 else np.pi/2; rows = [[x[0], x[1]/A, x[2]/A] for x in rows]    # drag number: force/(.5 x area)
print(' '.join('%s=%s' % z for z in a.items()), 'cell %.1e sec %.0f' % (h[0], time.time()-t0), '|', ' '.join('%.2f:%.4f' % (x[0], x[1]) for x in rows[::max(1, len(rows)//10)]), 'end %.4f (friction %.4f)' % tuple(rows[-1][1:]), 'tail %.0e' % (abs(w[-1]).max()/abs(w[0]).max()), flush=True)
json.dump(dict(args=a, rows=rows), open(sys.argv[1], 'w'))
