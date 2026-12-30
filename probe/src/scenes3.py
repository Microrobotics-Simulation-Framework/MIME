"""Scenes of R7RF3, box 2 x 1.6 x 1.2 in the room 8 x 6 x 6 (corner at the origin), viscosity 1, fluid at rest before t = 0. Force and torque: outside on the fluid through the body, room axes, torque about the body's centre.
straight: along x from (2.4, 3.07, 2.9); slant: box turned 30 degrees about z, along its own long axis from (2.55, 2.2, 2.9); turn: about z on the spot at (4.03, 3.07, 2.9) from -35 degrees, rate 1.
soft: speed = sin^2(pi t / (2 T0)) up to T0 = .4, then 1; sudden: speed 1 from t = 0 on.
free: box twice as dense as the fluid, at rest, pushed until t = .4 by a force and a torque fixed in the room, both x sin^2(pi t / .4), then left alone (it coasts and wobbles)."""
import numpy as np
HALF = (1., .8, .6); ROOM = (8., 6., 6.); T0 = .4; VOL = 8*np.prod(HALF)
def rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def way(start, stop=0.):
    if stop:
        s0, v0 = way(start); return (lambda t: s0(min(t, stop))), (lambda t: v0(t) if t <= stop+1e-9 else 0.)
    if start == 'sudden': return (lambda t: t), (lambda t: 1.)
    return (lambda t: t/2-T0/(2*np.pi)*np.sin(np.pi*t/T0) if t < T0 else t-T0/2), (lambda t: np.sin(np.pi*t/T0/2)**2 if t < T0 else 1.)
def scene3(name, start, rho, stop=0.):
    s, v = way(start, stop); z = np.zeros(3); o = dict(half=HALF, room=ROOM, free=False)
    if name == 'free':
        m = 2*rho*VOL; h = np.array(HALF); I = m/3*np.array([h[1]**2+h[2]**2, h[0]**2+h[2]**2, h[0]**2+h[1]**2]); q = 1/.2                      # mean of the pulse is 1/2 over .4: push = m_eff x speed
        P = (m+rho*VOL)*np.array([.9, .3, .1])*q; Tq = (I+.3*rho*VOL)*np.array([1.2, .9, 1.5])*q; g = lambda t: np.sin(np.pi*t/T0)**2 if t < T0 else 0.
        A = rz(.5); r = [(np.array([2.6+.45*i, 2.9+.3*j, 2.9+.2*i]), rz(b)) for i in (0, 1, 2, 3) for j in (0, 1) for b in np.linspace(0, 3.1, 9)]
        o.update(free=True, c0=np.array([2.7, 2.8, 2.9]), Q0=np.eye(3), mass=m, inertia=I, load=lambda t: (P*g(t), Tq*g(t)), reach=r); return o
    if name.startswith('fresh'):
        import scenes
        f = scenes.fresh(int(name[5:])); g = f['path']; Q = scenes.rot(g['tilt'][0], np.radians(g['tilt'][1])); c0, d = np.array(g['c0']), np.array(g['d']); o['half'] = f['body']['half']
    if name == 'small': c0, Q, d = np.array([2.1, 2.57, 2.4]), np.eye(3), np.array([1., 0, 0]); o['room'] = (6., 5., 5.)
    if name == 'cubl': c0, Q, d = np.array([2.2, 1.9, 1.9]), np.eye(3), np.array([1., 0, 0]); o['room'] = (5.6, 3.8, 3.8); o['half'] = (1., 1., 1.)
    if name.startswith('cubr'):                              # cube held in the middle of a room of half side given, walls travelling with it
        r = float(name[4:]); c0 = np.array([r, r, r]); o['room'] = (2*r, 2*r, 2*r); o['half'] = (1., 1., 1.); o.update(pose=lambda t: (c0, np.eye(3)), rate=lambda t: (np.array([v(t), 0, 0]), z)); return o
    if name == 'lane': c0, Q, d = np.array([1.6, 1.78, 1.46]), np.eye(3), np.array([1., 0, 0]); o['room'] = (6.5, 3.5, 3.)
    if name == 'spin': c0 = np.array([2.27, 2.23, 1.46]); o.update(room=(4.5, 4.5, 3.), pose=lambda t: (c0, rz(-35*np.pi/180+s(t))), rate=lambda t: (z, np.array([0, 0, v(t)]))); return o
    if name == 'tip': import scenes; c0, Q, d = np.array([2.1, 2.27, 2.23]), scenes.rot((1., 2., 3.), np.radians(35.)), np.array([1., 0, 0]); o['room'] = (5., 4.5, 4.5)
    if name == 'boxstop': c0, Q, d = np.array([6.65, 3.07, 2.9]), np.eye(3), np.array([1., 0, 0])
    if name == 'straight': c0, Q, d = np.array([2.4, 3.07, 2.9]), np.eye(3), np.array([1., 0, 0])
    if name == 'slant': Q = rz(np.pi/6); c0, d = np.array([2.55, 2.2, 2.9]), Q[:, 0]
    if name in ('turn', 'turnby'): c0 = np.array([4.03, 3.07, 2.9]); a0 = -35*np.pi/180 if name == 'turn' else -.3; o.update(pose=lambda t: (c0, rz(a0+s(t))), rate=lambda t: (z, np.array([0, 0, v(t)]))); return o
    o.update(pose=lambda t: (c0+s(t)*d, Q), rate=lambda t: (v(t)*d, z)); return o
