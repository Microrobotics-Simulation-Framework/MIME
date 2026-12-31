import soft, json, numpy as np, sys
o=[]
for g in (.08,.04,.008,.0008):
    for rho,G in ((100,1e3),(100,1e4),(1000,1e4),(1000,1e5)):
        for rule in ('back','two'):
            P,_=soft.solve(g,G,rho=rho,rule=rule,N=5); o.append(dict(gap=g,rho=rho,G=G,rule=rule,P=P.tolist(),sym=float(abs(P-P.T).max()/abs(P).max()))); print(g,rho,G,rule,np.diag(P).round(3).tolist(),round(P[0,2],3),'%.0e'%o[-1]['sym'],flush=True)
json.dump(o,open('../SOFT_ONE.json','w'))
