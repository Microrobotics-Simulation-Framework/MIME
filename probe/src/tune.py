"""tune.py FORM SCENES OUT: each declared number at half and at double, five scenes, whole cells; one line a run with the single loads and the holding error"""
import sys,os,json,time,importlib.util,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import score8; from scene8 import Scene
f,sc,out=sys.argv[1:4]; part=[int(v) for v in sys.argv[4].split('/')] if len(sys.argv)>4 else [0,1]
N=dict(str=dict(w=2.,turn=1.,near=2.,slot=4.,lay=3.,vary=2.,cap=3,face=.8,nq=6,kap=.45),
 lat=dict(W=2.,hb=.5,l1=.25,lift_=1e-8,slot=5.,circ=2.,gap=2.,ng=8),
 l1b=dict(W=2.,hb=.5,l1=.25,slot=5.,circ=2.,gap=2.,ng=8), l1c=dict(W=2.,hb=.5,l1=.25,c=1.,ng=8),
 joi=dict(tau=.2,reach=4.5,deep=6,w=1.,D=2.,ratio=5.,part=2.,coarse=.35,grow=.2,piece=.7,across=1.5,ng=6))[f]
P=dict(str='str/form.py',lat='lat/form.py',l1b='l1b/form.py',l1c='l1c/form1c.py',joi='joi/joi8.py')[f]; sys.path.insert(0,os.path.dirname(os.path.join(H,P)))
s=importlib.util.spec_from_file_location('form_',os.path.join(H,P)); F=importlib.util.module_from_spec(s); s.loader.exec_module(F)
R=[('as frozen',{})]+[('%s x %g'%(k,m),{k:(type(v)(max(1,round(v*m))) if isinstance(v,int) else v*m)}) for k,v in N.items() for m in (.5,2.) if not k.endswith('_')]
if f=='str': R=[r if r[1].get('face')!=1.6 else ('face .95',dict(face=.95)) for r in R]
if f=='joi': base={k:v for k,v in N.items()}
R=[r for i,r in enumerate(R) if i==0 or i%part[1]==part[0]]
for n in sc.split(','):
    S=Scene(H+'/scenes/%s.json'%n); z,own=score8.refer(S)
    for name,o in R:
        o=dict(base,**o) if f=='joi' else o; t=time.time()
        try: r=F.solve(S,1.,**o); c=score8.compare(S,r['P'],z['P']); d=dict(scene=n,set=name,single=c['single'],hold=c.get('hold_vector'),mix=c['mix'],worst=c['worst'],n=r['n'],pts=r['pts'],warn=r['warn'],sec=round(time.time()-t))
        except Exception as e: d=dict(scene=n,set=name,failed=repr(e)[:200],sec=round(time.time()-t))
        print(json.dumps(d),flush=True); open(out,'a').write(json.dumps(d)+'\n')
