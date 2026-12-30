"""python bar3.py cell depth: a bar from wall to wall without speed along it must give the plane form's numbers for its cross-section"""
import sys, numpy as np; from form3 import *; from scene3 import Body
class S: pass
def scene(half, c, room, Ly=2.):
    s = S(); s.name = 'bar'; s.room = np.array([room[0], Ly, room[1]]); s.al = 0.; s.old = None; s.names = ['x', 'z', 'turn']; b = Body(dict(name='bar', shape='box', c=[c[0], Ly/2, c[1]], ratio='rigid', rho=0., half=[half[0], 20., half[1]])); s.bodies = [b]; s.mu = lambda l: np.ones(len(l)); s.rho = lambda l: np.zeros(len(l)); s.force = lambda j, x, l: np.zeros((len(x), 3))
    s.resultant = lambda j, i: np.eye(6)[[0, 2, 4][j]]*Ly; return s
if __name__ == '__main__':
    half, c, room = (1., .6), (3.87, 3.06), (8., 6.); s = scene(half, c, room); f = Form3(s.bodies, s.room, 0., h=float(sys.argv[1]), depth=int(sys.argv[2]), bar=1e6, say=1, off=(.37, .5, .21), nt=2).solve(s); print('space, per length', (f.P/2.).round(7).tolist())
