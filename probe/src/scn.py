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
_old = scene; C0 = np.array([4.15, 3.05]); N_ = np.array([-1., 1])/2**.5; T_ = np.array([1., 1])/2**.5; R = .8
def film(name, q, g=lambda z, d: d):               # places of the discs and what they pass; q along the path
    if name == 'pair': a = np.arctan2(N_[1], N_[0]); w = g('w', .3); d = g('d', .002); G = .001*R; c = C0-N_*(R+G/2)*.75; return [disc(R, 160, (a, w, d)), disc(R, 160, (a+np.pi, w, d))], [np.r_[c, 0], np.r_[c+N_*(2*R+G)+T_*q, 0]]
    k = np.array([4.03, 2.27 if name == 'corner' else 2.57]); return [disc(R, 160, (-np.pi/2, .5, .004)), box(2, 1.6) if name == 'corner' else box(.05, 2)], [np.r_[k+[q, R+.01*R], 0], np.r_[k-([1., .8] if name == 'corner' else [0, 1.]), 0]]
def scene(name, k):
    w = name.split('-'); g = lambda z, d: float(k.pop(z, d))
    if w[0] in ('pair', 'corner', 'strand'):       # march along the path from q0, speed 1 after a smooth start; pair: the outline's corners roll with the line of centres
        qs = g('q', -.4); rho = g('rho', 100); sh, q0 = film(w[0], qs, g); i = 1 if w[0] == 'pair' else 0; way = np.r_[T_, 0] if i else np.array([1., 0, 0]); on = np.eye(2)[i][:, None]; S = dict(room=rect(8, 6), rho=rho, mu=1., T=.9, shapes=sh, q0=q0, told=lambda t: on*way*ramp(t)[1], pose=lambda t: np.array(q0)+on*way*ramp(t)[0])
        if i: G = 1.001*2*R/2; L = 2*R+.001*R; S['roll'] = lambda t: np.full(2, -np.arctan2(qs+ramp(t)[0], L)); S['roll0'] = S['roll'](0.)
        return S
    if w[0] == 'stop':                             # move, stop at t .5, stand still after .6
        S = _old('glide-'+w[1], k); q0 = np.array(S['q0'][0]); V = np.array([1., 0, .5]); r = ramp; f = lambda t: (r(t)[0]-r(t-.35)[0], r(t)[1]-r(t-.35)[1]); S.update(told=lambda t: [V*f(t)[1]], pose=lambda t: [q0+V*f(t)[0]]); return S
    return _old(name, k)
_o2 = scene
def scene(name, k):                                 # added: thin disc past a disc of radius 1, room 4 x 5.5 (as go.py); three: between two discs, room 4 x 6
    w = name.split('-'); g = lambda z, d: float(k.pop(z, d))
    if w[0] == 'tiltfloor':
        a = g('tilt', .2); rho = g('rho', 100); q0 = np.array([3.65, abs(np.sin(a))+.8*abs(np.cos(a))+g('gap', .02), a]); V = np.array([1., 0, 0]); return dict(room=rect(8, 6), rho=rho, mu=1., T=1., shapes=[box(2, 1.6)], q0=[q0], told=lambda t: [ramp(t)[1]*V], pose=lambda t: [q0+ramp(t)[0]*V])
    if w[0] in ('thin', 'three'):
        r, gap, q, rho = g('rb', .05), g('gap', .01), g('q', -.9), g('rho', 64); n = int(g('sides', 160)); m = int(g('small', 100)); y = 1.75 if w[0] == 'thin' else 2.75-1-gap-r+.25; A = disc(1., n, (np.pi/2, 1.2, g('d', .01)))
        sh = [A]+([-A] if w[0] == 'three' else [])+[disc(r, m)]; q0 = [np.r_[2., y, 0]]+([np.r_[2., y+2+2*gap+2*r, 0]] if w[0] == 'three' else [])+[np.r_[2.+q, y+1+gap+r, 0]]; on = np.zeros((len(sh), 3)); on[-1, 0] = 1
        S = dict(room=rect(4, 5.5 if w[0] == 'thin' else 6), rho=rho, mu=1., T=2., shapes=sh, q0=q0, told=lambda t: on*ramp(t)[1], pose=lambda t: np.array(q0)+on*ramp(t)[0])
        if w[0] == 'thin' and g('roll', 0): S['roll'] = lambda t: np.full(2, np.arctan2(1+gap+r, q+ramp(t)[0])); S['roll0'] = S['roll'](0.)       # outlines' corners turn with the line of centres
        return S
    return _o2(name, k)
_o3 = scene
def scene(name, k):                                 # added: speed 1 at once at t 0, stopped at once at t .5
    w = name.split('-')
    if w[0] == 'sudden': S = _o3('glide-'+w[1], k); q0 = np.array(S['q0'][0]); V = np.array([1., 0, 0]); S.update(told=lambda t: [V*(t < .5+1e-9)], pose=lambda t: [q0+V*min(t, .5)]); return S
    return _o3(name, k)
