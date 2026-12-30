"""python tctl.py cut A B : one body, and the same body cut in two and joined, same numbers wanted
   python tctl.py same A B .. : the frozen form3 and form3j (joined added), same digits wanted on scenes without joints"""
import sys; sys.path.insert(0,'r8ref'); import form3 as f0, form3j as f3, numpy as np; from scene3 import Scene3
np.set_printoptions(linewidth=200)
def go(f,n): r=f.solve(Scene3('r8ref/scenes3/%s.json'%n),1.); print('CTL',f.__name__,n,'unknowns',r['n'],'warn',r.get('warn'),flush=True); return np.asarray(r['P'])
if sys.argv[1]=='cut':
    A,B=[go(f3,n) for n in sys.argv[2:4]]; d=np.sqrt(np.diag(A)); print('CTL joined over one body, diagonal, %',(100*(np.diag(B)/np.diag(A)-1)).round(3)); print('CTL largest entry apart, % of sqrt(ii jj)',(100*np.abs(B-A)/d/d[:,None]).max().round(3))
else:
    for n in sys.argv[2:]: A,B=go(f0,n),go(f3,n); print('CTL',n,'largest relative change %.1e'%np.abs(B/A-1)[np.abs(A)>1e-6*np.abs(A).max()].max(),flush=True)
