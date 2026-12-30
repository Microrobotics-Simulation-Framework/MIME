"""luck.py: the builder's plus turned at random, middles written with 12 digits: how often does the old program lay points a hair from an edge?"""
import json, sys, copy, numpy as np, form3j, form3w; from scene3 import Scene3
def rot(a,t): a=np.array(a,float)/np.linalg.norm(a); K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
d0=json.load(open('scenes3/plus3.json')); c0=np.array(d0['bodies'][0]['c']); mv=lambda c:(c0+R@(np.array(c)-c0))
for q in range(int(sys.argv[1]), int(sys.argv[2])):
    r=np.random.default_rng([909,q]); R=rot(r.standard_normal(3), r.uniform(.2,.8)); d=copy.deepcopy(d0); d['name']='plus3u%d'%q
    Q0=np.array(d['bodies'][0]['Q'])
    for b,m in zip(d['bodies'],(0,.5,-.5)): b['c']=(c0+Q0@np.array([m,0,0])).tolist()
    for b in d['bodies']: b['c']=np.round(mv(b['c']),12).tolist(); b['Q']=(R@np.array(b['Q'])).tolist()
    for l in d['loads']:
        for p in l['parts']: p['f0']=(R@np.array(p['f0'])).tolist(); p['A']=(R@np.array(p['A'])@R.T).tolist(); p['c']=mv(p['c']).tolist()
    json.dump(d,open('scenes3/%s.json'%d['name'],'w')); S=Scene3(d); y=[(S.bodies[0].inv(S.bodies[k].fwd(np.array([0,s*.4,0.])[None]))[0,1]*s-.4) for k in (1,2) for s in (1,-1)]; o=[]
    for M in (form3j, form3w): F=M.Form(S,1.); x,w,lab,own,_=F.points(); near=np.min([b.dist(x) for b in F.b],0); m=(near<1e-6)&(lab==-1); neg=sum(int((b.S5(x[m])[0]<=0).sum()) for b in F.b); o.append((len(x), int(m.sum()), neg))
    print(q,'flush sides off by',['%.1e'%v for v in y],'ends off the face by',['%.1e'%(abs(S.bodies[0].inv(S.bodies[k].fwd(np.array([v,0,0.])[None]))[0,0])-.2) for k,v in ((1,-.3),(2,.3))],'old: points, within 1e-6, negative sums',o[0],'repaired',o[1],flush=True)
