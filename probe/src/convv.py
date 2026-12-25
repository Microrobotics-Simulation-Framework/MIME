import sys, json, numpy as np, model as M
h = float(sys.argv[1]); xc, yc = float(sys.argv[2]), float(sys.argv[3])
m = M.assemble(h, xc, yc, vertex=True); r = M.solve(m, 0.0)
V = np.array([x[2] for x in m['info']]) * h * h
md = np.abs((m['Bp'] @ r['u'] - m['gp'])[0::3]) / np.sqrt(V); k = int(np.argmax(md))
print(json.dumps(dict(h=h, xc=xc, yc=yc, nu=m['nu'], np=m['np'], Dv=r['D'], res=r['res'], mdmax=float(md[k]), mdmax_vol=float(V[k] / h / h),
                      mdrms=float(np.sqrt((V * md ** 2).sum() / V.sum())), mdmed=float(np.median(md)), hatmin=float(m['vmass'].min()))))
