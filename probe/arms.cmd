r9scc-6-s1	mkdir -p out ; python sh.py P1 H=.5 ; python sh.py P1 H=.25 ; python sh.py P1 H=.5 way=path width=.2 ; python sh.py S2 H=.25 ; true
r9scc-6-s2	mkdir -p out ; python sh.py T1 H=.25 ; python sh.py B2 H=.5 shifts=17 ; true
r9scc-6-c2	mkdir -p out ; python rf.py C2 dt=.0125 g_laywall=.02 ; python rf.py C2 dt=.00625 g_laywall=.02 ; true
r9scc-6-o1	mkdir -p out ; python rf.py O1 dt=.0125 ; python rf.py O1 dt=.00625 ; true
r9scc-6-x1	mkdir -p out ; python rf.py X1 dt=.0125 ; python rf.py X1 dt=.00625 ; true
