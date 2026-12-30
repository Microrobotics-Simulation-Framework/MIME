r9scc-1-p1	mkdir -p out ; python rf.py P1 dt=.0125 ; python rf.py P1 dt=.00625 ; true
r9scc-1-p2	mkdir -p out ; python rf.py P2 dt=.0125 ; python rf.py P2 dt=.00625 ; true
r9scc-1-s1	mkdir -p out ; python rf.py S1 dt=.0125 ; python rf.py S1 dt=.00625 ; true
r9scc-1-s2	mkdir -p out ; python rf.py S2 dt=.0125 ; python rf.py S2 dt=.00625 ; true
r9scc-1-t1	mkdir -p out ; python rf.py T1 dt=.0125 ; python rf.py T1 dt=.00625 ; true
r9scc-1-t2	mkdir -p out ; python rf.py T2 dt=.0125 ; python rf.py T2 dt=.00625 ; true
r9scc-1-b1	mkdir -p out ; python rf.py B1 dt=.0125 g_laywall=.02 ; python rf.py B1 dt=.00625 g_laywall=.02 ; true
r9scc-1-b2	mkdir -p out ; python rf.py B2 dt=.0125 g_laywall=.02 ; python rf.py B2 dt=.00625 g_laywall=.02 ; true
r9scc-1-a1	mkdir -p out ; python rf.py A1 dt=.0125 ; python rf.py A1 dt=.00625 ; true
r9scc-1-l1	mkdir -p out ; python rf.py L1 dt=.0125 ; python rf.py L1 dt=.00625 ; true
r9scc-1-g1	mkdir -p out ; python rf.py G1 dt=.0125 ; python rf.py G1 dt=.00625 ; true
r9scc-1-fp	mkdir -p out ; python fm.py P1 H=.5 dt=.05 ; python fm.py P1 H=.5 dt=.025 ; python fm.py P1 H=.25 dt=.05 ; python fm.py P1 H=.25 dt=.025 ; python fm.py P2 H=.5 dt=.05 ; python fm.py P2 H=.5 dt=.025 ; python fm.py P2 H=.25 dt=.05 ; python fm.py P2 H=.25 dt=.025 ; python fm.py P1 H=.5 dt=.05 dens=10 h0=.007 ; python fm.py P1 H=.5 dt=.025 dens=10 h0=.007 ; python fm.py P1 H=.5 dt=.0125 ; true
r9scc-1-fs	mkdir -p out ; python fm.py S1 H=.25 dt=.05 ; python fm.py S1 H=.25 dt=.025 ; python fm.py S1 H=.25 dt=.0125 ; python fm.py S2 H=.25 dt=.05 ; python fm.py S2 H=.25 dt=.025 ; python fm.py S2 H=.25 dt=.0125 ; python fm.py S1 H=.5 dt=.05 ; python fm.py S2 H=.5 dt=.05 ; true
r9scc-1-ft	mkdir -p out ; python fm.py T1 H=.25 dt=.05 ; python fm.py T1 H=.25 dt=.025 ; python fm.py T1 H=.25 dt=.0125 ; python fm.py T2 H=.25 dt=.05 ; python fm.py T2 H=.25 dt=.025 ; python fm.py T2 H=.25 dt=.0125 ; python fm.py T1 H=.5 dt=.05 ; python fm.py T2 H=.5 dt=.05 ; true
r9scc-1-fb	mkdir -p out ; python fm.py B1 H=.5 dt=.05 ; python fm.py B1 H=.5 dt=.025 ; python fm.py B2 H=.5 dt=.05 ; python fm.py B2 H=.5 dt=.025 ; python fm.py A1 H=.5 dt=.05 ; python fm.py A1 H=.5 dt=.025 ; python fm.py L1 H=.5 dt=.05 ; python fm.py L1 H=.5 dt=.025 ; python fm.py G1 H=.5 dt=.05 ; python fm.py G1 H=.5 dt=.025 ; python fm.py A1 H=.25 dt=.05 ; python fm.py L1 H=.25 dt=.05 ; python fm.py G1 H=.25 dt=.05 ; python fm.py B1 H=.25 dt=.05 ; python fm.py B2 H=.25 dt=.05 ; true
