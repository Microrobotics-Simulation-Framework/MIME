a	mkdir -p out ; python fm.py Q1 H=.25 dt=.05 ; python fm.py Q1 H=.25 dt=.05 weak=1e-5
b	mkdir -p out ; python fm.py Q1 H=.25 dt=.025 weak=1e-5
c	mkdir -p out ; python fm.py Q2 H=.25 dt=.05 ; python fm.py Q2 H=.25 dt=.05 weak=1e-5
d	mkdir -p out ; python fm.py Q1 H=.5 dt=.05 weak=4e-5 ; python fm.py Q1 H=.5 dt=.025 weak=4e-5 ; python fm.py Q2 H=.5 dt=.05 weak=4e-5
