r9scc-13-a	mkdir -p out ; python sp_.py C1 dt=.05 more=9,13 ; python sp_.py C1 dt=.025 more=9 ; true
r9scc-13-b	mkdir -p out ; python sp_.py C2 dt=.05 more=9 ; python sp_.py C2 dt=.025 ; true
r9scc-13-c	mkdir -p out ; python sp_.py Q1 h0=.13 dt=.05 ; true
r9scc-13-d	mkdir -p out ; python sp_.py Q1 h0=.13 dt=.025 ; true
r9scc-13-e	mkdir -p out ; python sp_.py Q1 h0=.25 dt=.05 ; python sp_.py Q1 h0=.25 dt=.025 ; true
r9scc-13-f	mkdir -p out ; python sp_.py C1 H=.25 dt=.05 more=9 ; python sp_.py C2 H=.25 dt=.05 ; true
