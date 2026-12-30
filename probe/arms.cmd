r9scc-9-a	mkdir -p out ; python sh.py S2 H=.125 shifts=17 width=.25 ; true
r9scc-9-b	mkdir -p out ; python sh.py S2 H=.25 tau=1e-9 ; python sh.py S2 H=.25 tau=1e-4 ; python sh.py S2 H=.5 ; true
r9scc-9-c	mkdir -p out ; python sh.py S2 H=.25 T=1 dt=.05 ; python sh.py S1 H=.25 ; true
r9scc-9-d	mkdir -p out ; python sh.py S2 H=.25 dt=.025 ; python sh.py P2 H=.5 ; true
