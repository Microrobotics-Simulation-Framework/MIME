import cProfile,pstats,sys,mscene as ms,mform_r6mt3 as F
F.solve(ms.openset()['S4_bar_flat']); q=ms.marches()[sys.argv[1]] if sys.argv[1] in ms.marches() else [ms.openset()[sys.argv[1]]]
p=cProfile.Profile(); p.enable(); o=F.solve(q[0]); 
if len(q)>1: o=F.solve(q[1],old=o)
p.disable(); print(o.info); pstats.Stats(p).sort_stats('tottime').print_stats(16)
