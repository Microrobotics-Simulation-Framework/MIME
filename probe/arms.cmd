jc_r0	python rf.py jc_r0.json case=joint a=2.223 b=.712 w=.401 mu=.055 rhob=4.862 G=.708 g=.18 ratio=1e8 hf=0.1 amax=0.15 dt=0.02
jc_r1	python rf.py jc_r1.json case=joint a=2.223 b=.712 w=.401 mu=.055 rhob=4.862 G=.708 g=.18 ratio=1e8 hf=0.06 amax=0.08 dt=0.01
s40m_r5	python rf.py s40m_r5.json case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 hf=.015 amax=.01 dt=.005
s40h_r5	python rf.py s40h_r5.json case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 hf=.015 amax=.01 dt=.005
