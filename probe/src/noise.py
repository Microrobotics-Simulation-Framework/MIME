"""slopes of the flow's functions at a distance d (cells) from a face: along-face stretch t.D.t of every function against d = 1e-5"""
import numpy as np, core, kit
from core import Field
from laws.viscosity import Viscosity
from laws.conduct import Conduct
S = kit.Scene(12, 'box', .15); s = core.Space(dict(room=S.room, polys=[S.P], laws=[[Viscosity(1.), Conduct(1., 'T')]]*2, fields=[Field('v', 'flow'), Field('T', 'plain')]), 1., tuple(S.shift)); P = S.P; p, q = P[0], P[1]; L = np.hypot(*(q-p)); t = (q-p)/L; n = np.array([t[1], -t[0]]); x = p+np.linspace(.3, .31, 40)[:, None]*(q-p); r = {}
for d in (1e-3, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
    A = []; B = []
    for g, C in s.cells(x+d*n, 0): D = C['v'][2]; A.append(np.einsum('i,j,ijnm->nm', t, t, D)); B.append(np.einsum('i,inm->nm', n, C['T'][2])); break
    r[d] = (A[0], B[0])
for d, (A, B) in r.items(): kit.say(dict(d=d, flow_stretch_off=float(abs(A-r[1e-5][0][:len(A)]).max()), of=float(abs(r[1e-5][0]).max()), heat_slope_off=float(abs(B-r[1e-5][1]).max()), of_=float(abs(r[1e-5][1]).max())))
