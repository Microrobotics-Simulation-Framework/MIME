"""Scenes for run.py. Room 8 x 6, viscosity 1, bodies: box 2 x 1.6 with sharp corners, disc of radius .8. Speed 1 or turning rate 1 after a smooth start of .25."""
import numpy as np
rect = lambda w, h: np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
def disc(r, n, fine=None):                         # same area as the round one. fine: (middle angle, half width, step)
    if fine is None: a = 2*np.pi*np.arange(n)/n
    else: m, w, d = fine; k = int(round(2*w/d)); b = m-w+2*w*np.arange(k+1)/k; j = int(round((2*np.pi-2*w)/(2*np.pi/n))); a = np.r_[b, m+w+(2*np.pi-2*w)*np.arange(1, j)/j]
    p = r*np.stack([np.cos(a), np.sin(a)], 1); e = np.diff(np.r_[a, a[0]+2*np.pi]); l = np.roll(e, 1); return p*(1+(e**2+l**2)/24)[:, None]
def box(w, h): return np.array([[-w, -h], [w, -h], [w, h], [-w, h]], float)/2
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
def scene(name, k):
    g = lambda z, d: float(k.pop(z, d)); rho, mu = g('rho', 1000), g('mu', 1); S = dict(room=rect(8, 6), rho=rho, mu=mu, T=1.); w = name.split('-'); n = int(g('sides', 240))
    if w[0] in ('glide', 'spin', 'tour'):          # tour: along a slope and turning at once
        V = np.array(dict(glide=[1, 0, 0], spin=[0, 0, 1], tour=[.8, .6, 1])[w[0]], float); c = [4.15, 3.05] if w[0] == 'spin' else [3.65, .82 if w[-1] == 'floor' else 3.05]; q0 = np.r_[c, 0.]
        S.update(shapes=[disc(.8, n) if w[1] == 'disc' else box(2, 1.6)], q0=[q0], told=lambda t: [ramp(t)[1]*V], pose=lambda t: [q0+ramp(t)[0]*V])
    elif w[0] == 'free':                           # let go with speed and spin, no force: only the fluid slows it. Body density rb x fluid's
        rb, A, J = g('rb', 1), (np.pi*.64 if w[1] == 'disc' else 3.2), (np.pi*.8**4/2 if w[1] == 'disc' else 3.2*(4+2.56)/12); S.update(shapes=[disc(.8, n) if w[1] == 'disc' else box(2, 1.6)], q0=[[3.65, 3.05, 0.]], V0=[[0., 0, 0]], M=[[rb*rho*A, rb*rho*A, rb*rho*J]]); f = np.array([g('fx', 1), g('fy', 0), g('tq', .5)])*rb*rho*np.array([A, A, J])*4; S['F'] = lambda t, q: f*(1-ramp(t)[1])/1. 
    return S
