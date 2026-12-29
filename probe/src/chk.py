"""The six flows: slopes against differences of speeds, speeds against curl of the potential, rigid where c = 1; whole flow read against rows."""
import numpy as np
from rig import rigid, E3
from kern import HI
def jets(x, d): r = np.sqrt((x**2).sum(1) + .3); f = np.exp(-r); O = np.zeros((len(x), 10)); O[:, 0] = f; O[:, 1:4] = -f[:, None] * x / r[:, None]; [O.__setitem__((slice(None), HI[i, j]), f * (x[:, i] * x[:, j] / r**2 * (1 + 1 / r) - (i == j) / r)) for i in range(3) for j in range(3)]; return O
x = np.random.default_rng(0).standard_normal((50, 3)); R = lambda x: rigid(jets(x, 0), x, HI, E3); o = R(x); e = 1e-5; D = np.stack([(R(x + e * i) - R(x - e * i))[:, 9:] / (2 * e) for i in np.eye(3)], 2); print('slopes off', np.abs(D.reshape(50, 9, 6) - o[:, :9]).max(), 'div', np.abs(o[:, 0] + o[:, 4] + o[:, 8]).max())
c = np.zeros((50, 10)); c[:, 0] = 1; o = rigid(c, x, HI, E3); U = np.concatenate([np.tile(np.eye(3), (50, 1, 1)), np.stack([np.cross(i, x) for i in np.eye(3)], 2)], 2); print('rigid off', np.abs(o[:, 9:] - U).max(), 'strain', np.abs(o[:, :9].reshape(50, 3, 3, 6) + o[:, :9].reshape(50, 3, 3, 6).transpose(0, 2, 1, 3)).max())
