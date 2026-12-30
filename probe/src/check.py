import sys, numpy as np, form
from g2 import *
def ramp(t, tr=.25): z = min(max(t/tr, 0.), 1.); return (tr*(z**3-z**4/2) if t < tr else tr/2+t-tr), z*z*(3-2*z)
if sys.argv[1] == 'step': X = form.one_step([.8, .8], pair(0.)); print({k: np.round(v, 2).tolist() for k, v in read(X).items()})
else: form.march([.8, .8], lambda t: pair(-.4+ramp(t)[0]), lambda t: [(0, 0, 0), (*(ramp(t)[1]*TT), 0)], 100., float(sys.argv[2]), int(round(.9/float(sys.argv[2]))), say=True)
