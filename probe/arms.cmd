s10l_r0	python rf.py s10l_r0.json case=joint b=0.2 G=30 L=12 rhob=0.3 g=1.6 T=1.6 Om=.2 wide=2.5 hf=0.1 amax=0.15 dt=0.02
s10l_r1	python rf.py s10l_r1.json case=joint b=0.2 G=30 L=12 rhob=0.3 g=1.6 T=1.6 Om=.2 wide=2.5 hf=0.06 amax=0.08 dt=0.01
s10m_r0	python rf.py s10m_r0.json case=joint b=0.2 G=30 L=12 rhob=2 g=0.25 T=1.6 Om=.2 wide=2.5 hf=0.1 amax=0.15 dt=0.02
s10m_r1	python rf.py s10m_r1.json case=joint b=0.2 G=30 L=12 rhob=2 g=0.25 T=1.6 Om=.2 wide=2.5 hf=0.06 amax=0.08 dt=0.01
s10h_r0	python rf.py s10h_r0.json case=joint b=0.2 G=30 L=12 rhob=8 g=0.07 T=1.6 Om=.2 wide=2.5 hf=0.1 amax=0.15 dt=0.02
s10h_r1	python rf.py s10h_r1.json case=joint b=0.2 G=30 L=12 rhob=8 g=0.07 T=1.6 Om=.2 wide=2.5 hf=0.06 amax=0.08 dt=0.01
s20l_r0	python rf.py s20l_r0.json case=joint b=0.1 G=100 L=8 rhob=0.3 g=1.4 T=1.6 Om=.2 wide=1.6 hf=0.1 amax=0.0666667 dt=0.02
s20l_r1	python rf.py s20l_r1.json case=joint b=0.1 G=100 L=8 rhob=0.3 g=1.4 T=1.6 Om=.2 wide=1.6 hf=0.06 amax=0.0355556 dt=0.01
s20m_r0	python rf.py s20m_r0.json case=joint b=0.1 G=100 L=8 rhob=2 g=0.2 T=1.6 Om=.2 wide=1.6 hf=0.1 amax=0.0666667 dt=0.02
s20m_r1	python rf.py s20m_r1.json case=joint b=0.1 G=100 L=8 rhob=2 g=0.2 T=1.6 Om=.2 wide=1.6 hf=0.06 amax=0.0355556 dt=0.01
s20h_r0	python rf.py s20h_r0.json case=joint b=0.1 G=100 L=8 rhob=8 g=0.06 T=1.6 Om=.2 wide=1.6 hf=0.1 amax=0.0666667 dt=0.02
s20h_r1	python rf.py s20h_r1.json case=joint b=0.1 G=100 L=8 rhob=8 g=0.06 T=1.6 Om=.2 wide=1.6 hf=0.06 amax=0.0355556 dt=0.01
s40l_r0	python rf.py s40l_r0.json case=joint b=0.05 G=400 L=6 rhob=0.3 g=2.5 T=0.8 Om=.2 wide=0.57 hf=0.05 amax=0.0375 dt=0.02
s40l_r1	python rf.py s40l_r1.json case=joint b=0.05 G=400 L=6 rhob=0.3 g=2.5 T=0.8 Om=.2 wide=0.57 hf=0.03 amax=0.02 dt=0.01
s40m_r0	python rf.py s40m_r0.json case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 hf=0.05 amax=0.0375 dt=0.02
s40m_r1	python rf.py s40m_r1.json case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 hf=0.03 amax=0.02 dt=0.01
s40h_r0	python rf.py s40h_r0.json case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 hf=0.05 amax=0.0375 dt=0.02
s40h_r1	python rf.py s40h_r1.json case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 hf=0.03 amax=0.02 dt=0.01
o25_r0	python rf.py o25_r0.json case=joint rhob=2 b=.25 G=40 g=.15 Om=.5 hf=0.1 amax=0.15 dt=0.02
o25_r1	python rf.py o25_r1.json case=joint rhob=2 b=.25 G=40 g=.15 Om=.5 hf=0.06 amax=0.08 dt=0.01
o15_r0	python rf.py o15_r0.json case=joint rhob=2 b=.15 G=100 g=.1 Om=.5 hf=0.1 amax=0.15 dt=0.02
o15_r1	python rf.py o15_r1.json case=joint rhob=2 b=.15 G=100 g=.1 Om=.5 hf=0.06 amax=0.08 dt=0.01
t10l_r0	python rf.py t10l_r0.json case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 T=4 w=1 ratio=1e4 hf=0.1 amax=0.15 dt=0.04
t10l_r1	python rf.py t10l_r1.json case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 T=4 w=1 ratio=1e4 hf=0.06 amax=0.08 dt=0.02
t10h_r0	python rf.py t10h_r0.json case=tail b=.2 G=150 rhob=5 mu=.01 sw=.1 T=5 w=1 ratio=1e4 hf=0.1 amax=0.15 dt=0.04
t10h_r1	python rf.py t10h_r1.json case=tail b=.2 G=150 rhob=5 mu=.01 sw=.1 T=5 w=1 ratio=1e4 hf=0.06 amax=0.08 dt=0.02
t20h_r0	python rf.py t20h_r0.json case=tail b=.1 G=600 rhob=5 mu=.01 sw=.05 T=4 w=1 ratio=1e4 L=8 wide=1.5 hf=0.1 amax=0.0666667 dt=0.04
t20h_r1	python rf.py t20h_r1.json case=tail b=.1 G=600 rhob=5 mu=.01 sw=.05 T=4 w=1 ratio=1e4 L=8 wide=1.5 hf=0.06 amax=0.0355556 dt=0.02
t20l_r0	python rf.py t20l_r0.json case=tail b=.1 G=600 rhob=.5 mu=.02 sw=.05 T=3 w=1 ratio=1e4 L=8 wide=1.5 hf=0.1 amax=0.0666667 dt=0.04
t20l_r1	python rf.py t20l_r1.json case=tail b=.1 G=600 rhob=.5 mu=.02 sw=.05 T=3 w=1 ratio=1e4 L=8 wide=1.5 hf=0.06 amax=0.0355556 dt=0.02
t40h_r0	python rf.py t40h_r0.json case=tail b=.05 G=2000 rhob=8 mu=.01 sw=.03 T=2 w=1 ratio=1e4 L=6 wide=.9 hf=0.05 amax=0.0375 dt=0.04
t40h_r1	python rf.py t40h_r1.json case=tail b=.05 G=2000 rhob=8 mu=.01 sw=.03 T=2 w=1 ratio=1e4 L=6 wide=.9 hf=0.03 amax=0.02 dt=0.02
js20_r0	python rf.py js20_r0.json case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 hf=0.1 amax=0.0666667 dt=0.02
js20_r1	python rf.py js20_r1.json case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 hf=0.06 amax=0.0355556 dt=0.01
sw15_r0	python rf.py sw15_r0.json case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 hf=0.1 amax=0.15 dt=0.02
sw15_r1	python rf.py sw15_r1.json case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 hf=0.06 amax=0.08 dt=0.01
