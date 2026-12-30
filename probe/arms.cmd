r9scc-12-a	mkdir -p out ; python be.py O1 dt=.05 ; python be.py X1 dt=.05 ; python be.py Q3 dt=.05 roll=2 ; true
r9scc-12-b	mkdir -p out ; python be.py C2 dt=.05 g_laywall=.02 ; python be.py C1 dt=.05 g_laywall=.02 ; python be.py C2 dt=.025 g_laywall=.02 ; true
r9scc-12-c	mkdir -p out ; python fm.py Q3 H=.25 dt=.025 lay=1.2 T=2.5 ; python fm.py Q1 H=.25 dt=.0125 ; python fm.py Q1 H=.5 dt=.0125 ; python js.py flm S2 n=41 H=.5 ; true
r9scc-12-d	mkdir -p out ; python sh.py T1 H=.25 tau=1e-9 shifts=13 ; python sh.py P2 H=.25 ; true
