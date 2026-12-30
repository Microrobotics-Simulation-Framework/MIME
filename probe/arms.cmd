r9scc-8-f	mkdir -p out ; for s in BB1 BB2 ; do python fm.py $s H=.5 dt=.05 ; python fm.py $s H=.5 dt=.025 ; python fm.py $s H=.5 dt=.0125 ; python fm.py $s H=.25 dt=.05 ; done ; true
r9scc-8-r	mkdir -p out ; python rf.py BB1 dt=.00625 g_laywall=.02 ; python rf.py BB2 dt=.00625 g_laywall=.02 ; true
