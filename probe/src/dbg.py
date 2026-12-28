import time, sys; from scn import *
nm, mu, h = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
for K in [float(k) for k in sys.argv[4:]]:
    t=time.time(); d=flow(nm,mu,K or None,h,fine=False); print(nm,mu,K,h,*('\n    %s %s' % (k, d[k]) for k in ('own','err','mix','shape_pt','shape_av','press_pt','press_av','pull_pt1','pull_av1','ev1','pull_pt0.5','pull_av0.5','ev0.5') if k in d),round(time.time()-t),flush=True)
