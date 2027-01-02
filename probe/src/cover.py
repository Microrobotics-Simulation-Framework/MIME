"""cover.py: lines of the compiled part never reached, over several small scenes (compiler off). Comparisons only"""
import sys,os; os.environ['NUMBA_DISABLE_JIT']='1'; sys.path.insert(0,'.'); import numpy as np, kern, form as fo, scene as sc
K=kern.__file__; seen=set()
def tr(f,e,a):
    if f.f_code.co_filename!=K: return None
    def l(f,e,a): seen.add(f.f_lineno); return l
    seen.add(f.f_lineno); return l
import dis,types
src=open(K).read(); co=compile(src,K,'exec'); allL=set()
def walk(c,top=True):
    if not top: allL.update(x[2] for x in c.co_lines() if x[2])
    [walk(k,False) for k in c.co_consts if isinstance(k,types.CodeType)]
walk(co); F=sys.argv[1:]
for a in F:
    f,n,p,lev=a.split(':'); s=sc.Scene('%s.json'%f,n,p); G=fo.Form(s.room,s.bodies,s.rho,s.mu,.05,float(lev),s.mass); g=np.random.default_rng(0); q=s.q0+0
    bent={i:(b.G.X@np.array([[np.cos(s.q0[i-1,2]),np.sin(s.q0[i-1,2])],[-np.sin(s.q0[i-1,2]),np.cos(s.q0[i-1,2])]])+s.q0[i-1,:2],0*b.G.X) for i,b in enumerate(G.B) if b.soft}
    sys.settrace(tr); c=G.place(q[G.rigid],np.ones_like(q[G.rigid]),bent); pc=G.pieces(c); G.sums(c,pc,7,g.normal(size=G.n)); G.sums(c,pc,8,g.normal(size=G.n)); G.weak(c); sys.settrace(None); print(a,len(seen),'of',len(allL),flush=True)
L=src.split('\n'); d=sorted(l for l in allL-seen if not L[l-1].lstrip().startswith(('def','@'))); print(len(d)); [print(l,L[l-1][:150]) for l in d]
