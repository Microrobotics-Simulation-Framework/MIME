import sys
import cProfile,pstats, run, bnd, model as M, space as SP
s = M.Scene(run.case(dict(kind='wave', par=dict(A=3e-4,m=64,gap=7e-4))), (.21,.37,.5), {**M.OPT, **run.RULE}); g=s.geom()
p=cProfile.Profile(); p.enable(); bnd.upper(s,g); p.disable(); pstats.Stats(p).sort_stats('tottime').print_stats(14)
