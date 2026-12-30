r9scc-7-q	mkdir -p out ; for s in Q1 Q2 ; do for d in .05 .025 ; do python fm.py $s H=.5 dt=$d ; python fm.py $s H=.25 dt=$d ; done ; done ; python be.py Q1 dt=.05 g_laywall=.05 ; true
r9scc-7-r	mkdir -p out ; python rf.py Q1 dt=.0125 ; python rf.py Q1 dt=.00625 ; python rf.py Q2 dt=.0125 ; true
r9scc-7-f	mkdir -p out ; python fm.py P1 H=.125 dt=.05 ; python fm.py S2 H=.125 dt=.05 ; python fm.py T1 H=.125 dt=.05 ; python fm.py P1 H=.125 dt=.025 ; true
r9scc-7-m	mkdir -p out ; python fm.py mpair H=.5 dt=.05 ; python fm.py mpair H=.5 dt=.025 ; python fm.py mpair H=.25 dt=.05 ; python be.py mpair dt=.05 ; python be.py mpair dt=.025 ; python rf.py mpair dt=.0125 ; python rf.py mpair dt=.00625 ; true
