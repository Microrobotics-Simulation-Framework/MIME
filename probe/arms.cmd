a	mkdir -p out ; python fm.py Q1 H=.25 dt=.025 gr=20
b	mkdir -p out ; python fm.py Q1 H=.25 dt=.025 gr=20 gt=10 gs=10 chi0=.97
c	mkdir -p out ; python fm.py Q1 H=.25 dt=.025 chi0=.97
d	mkdir -p out ; python fm.py Q1 H=.5 dt=.025 gr=4 ; python fm.py Q1 H=.5 dt=.025 lay=.8 B=1. ; python fm.py Q1 H=.5 dt=.025 gr=20
