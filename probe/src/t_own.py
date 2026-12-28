import numpy as np, own
P = np.array([[0, 0], [1.6, 0], [1.6, .6], [.6, .6], [.6, 1.6], [0, 1.6.__float__()]])
y = np.array([[.6+z, .6] for z in (.5, .1, .01)]+[[.8, 0.], [0., .3]]); n = np.array([[0, 1.]]*3+[[0, -1.], [-1., 0]])
print(own.invc2(y, n, np.c_[P, np.roll(P, -1, 0)])**-.5)
S, C = own.fields(P, [.25, .05, .01, .002]); print(len(S), C.shape, abs(C).max())
