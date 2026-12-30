r9scc-3-g1	mkdir -p out ; python ga.py P1 dt=.05 ; python js.py ga P1 a=0 n=13 ; python js.py ga P1 n=13 ; python ga.py P1 dt=.025 ; true
r9scc-3-g2	mkdir -p out ; python ga.py P2 h=.2 dt=.05 ; python ga.py P2 h=.2 dt=.025 ; true
r9scc-3-g3	mkdir -p out ; python js.py ga ctl a=0 n=21 ; python js.py ga ctl n=21 ; python js.py ga ctl a=0 n=21 fine=2 ; python js.py ga ctl n=21 fine=2 ; true
