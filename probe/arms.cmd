r9scc-4-s2	mkdir -p out ; python be.py S2 dt=.05 ; python be.py S2 dt=.025 ; true
r9scc-4-t2	mkdir -p out ; python be.py T2 dt=.05 ; python be.py T2 dt=.025 ; true
r9scc-4-b1	mkdir -p out ; python be.py B1 dt=.05 g_laywall=.02 ; python be.py B1 dt=.025 g_laywall=.02 ; true
r9scc-4-b2	mkdir -p out ; python be.py B2 dt=.05 g_laywall=.02 ; python be.py B2 dt=.025 g_laywall=.02 ; true
