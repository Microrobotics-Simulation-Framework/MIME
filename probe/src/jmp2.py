"""jmp2.py H LINE DT OUT S0 N: one place of a line looked at closer, with the sums as they are and made finer (theta 1/2, 64 points a triangle, 8 x 8 strips). From jmp.py H LINES DT OUT: forces of step 2 (from rest, told constant speeds) along slides of the starting place. 20 lines drawn by seed 7; even numbers of each five: a body along another's skin, one towards it (log gap), one turning, one box, one by a wall.
Jump = sixth differences / 10 (a unit step reads 1 / 10 .. 1) over the largest force; then again eight times finer at the worst place: a smooth curve's reading falls by 8^6, a jump's stays."""
import sys, json, math, numpy as np, time
import march as mc, step as st
H, dt = float(sys.argv[1]), float(sys.argv[3]); r = np.random.default_rng(7); U = r.uniform
def draw(k):
    R0 = U(.5, .85); kind = k % 5; g = float(np.exp(U(np.log(.004), np.log(.25)))); a = U(0, 2*np.pi); A = dict(R=R0) if kind != 3 else dict(box=[U(1.1, 1.8), U(.9, 1.4)]); small = k % 2 == 1; B = dict(R=U(.05, .15) if small else U(.3, .7)) if kind in (0, 1, 3) else dict(box=[U(.9, 1.5), U(.8, 1.2)])
    V = np.zeros((2, 3)); V[0, :2] = U(-.3, .3, 2); V[0, 2] = U(-.5, .5) if 'box' in A else 0; V[1, :2] = U(-1, 1, 2); V[1, 2] = U(-.5, .5); q = [[U(3.4, 4.6), U(2.7, 3.3), U(0, 6)], [0, 0, U(0, 6)]]; return dict(kind=kind, g=g, a=a, B=[A, B], V=V, q0=np.array(q), rho=float(U(80, 200)*(10 if k % 4 == 3 else 1)))
L = [draw(k) for k in range(40)]
def place(z, s):
    """the second body's place and the first's at the slide's number s"""
    q = z['q0'].copy(); A, B = z['B']; k = z['kind']; g = z['g']; a = z['a']
    if k == 1: g = z['g']*math.exp(3*s)             # towards / away: log gap
    elif k in (0, 3): a = a+s                       # round the first
    if k == 4:                                      # a box sliding along the floor at gap g, the other far
        q[0] = [2.2, 4.2, q[0, 2]]; w, h = np.array(B['box'])/2; q[1] = [4.5+s, h+g, 0]; return q
    if k == 2: q[1, 2] += s; q[0] = [3., 3., q[0, 2]]
    u = np.array([math.cos(a), math.sin(a)]); rad = lambda b, t: b['R'] if 'R' in b else None
    if 'R' in A and 'R' in B: d = A['R']+B['R']+g
    else:                                           # least distance by bisection on the centre distance
        import free as fr
        room = [1e3, 1e3]; lo, hi = .2, 4.
        for _ in range(60):
            m = (lo+hi)/2; p = q.copy(); p[0, :2] = 500; p[1, :2] = 500+m*u; G = fr.gaps(dict(bodies=[A, B], room=room), p)[-1] if k in (2, 3) else 0
            lo, hi = (m, hi) if G < g else (lo, m)
        d = hi
    q[1, :2] = q[0, :2]+d*u; return q
def run(F, z, s):
    q0, V = place(z, s), z['V']; S = st.Sim(F, q0, [True, True], 2); o = []
    for k in range(2): f, b = S.step(dt, (q0+(k+1)*dt*V), V, lambda x: ((q0+(k+x)*dt*V).ravel(), V.ravel())); S.accept()
    return f.ravel()
import table as tb
k = int(sys.argv[2]); z = L[k]; c, n = float(sys.argv[5]), int(sys.argv[6]); O = {}
F = mc.build(dict(room=[8, 6], mu=1., bodies=z['B']), H, z['rho'], hard=z['rho'] > 500)
for w in ('asis', 'finer'):
    if w == 'finer': F.theta = .5; F.rule((tb.product(8), 8))
    HS = [float(x) for x in __import__('os').environ.get('HS', '1.5e-3 1e-4').split()]
    for h in HS if w == 'asis' else HS[:1]:
        Y = np.array([run(F, z, c+i*h) for i in range(n)]); O['%s %g' % (w, h)] = Y.tolist(); m = abs(Y).max(); d3 = np.diff(Y, 3, axis=0); print(w, h, 'size', m.round(2), 'third differences worst %', (100*abs(d3).max(0)/m).round(4), flush=True); print(Y.round(3), flush=True); json.dump(O, open(sys.argv[4], 'w'))
