r9scc-10-a	mkdir -p out ; python fm.py Q3 H=.5 dt=.05 ; python fm.py Q3 H=.25 dt=.05 ; python fm.py Q3 H=.25 dt=.025 ; python fm.py Q3 H=.5 dt=.025 ; true
r9scc-10-b	mkdir -p out ; python fm.py Q1 H=.25 dt=.025 tau=1e-4 ; python fm.py Q1 H=.25 dt=.025 tau=1e-3 ; python fm.py Q1 H=.25 dt=.025 gr=14 ; python fm.py Q1 H=.25 dt=.025 gt=10 gs=10 ; python fm.py Q1 H=.25 dt=.025 lay=1.2 ; true
r9scc-10-c	mkdir -p out ; python rf.py Q3 dt=.0125 ; true
