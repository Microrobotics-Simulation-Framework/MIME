s10l_n3	python cs.py s10l_n3 case=joint b=0.2 G=30 L=12 rhob=0.3 g=1.6 T=1.6 Om=.2 wide=2.5 h=0.2 H=0.2 dt=0.02 rg=3
s10l_c3	python cs.py s10l_c3 case=joint b=0.2 G=30 L=12 rhob=0.3 g=1.6 T=1.6 Om=.2 wide=2.5 h=0.4 H=0.2 dt=0.02 rg=3 , case=joint b=0.2 G=30 L=12 rhob=0.3 g=1.6 T=1.6 Om=.2 wide=2.5 h=0.5 H=0.2 dt=0.02 rg=3
s10m_n3	python cs.py s10m_n3 case=joint b=0.2 G=30 L=12 rhob=2 g=0.25 T=1.6 Om=.2 wide=2.5 h=0.2 H=0.2 dt=0.02 rg=3
s10m_c3	python cs.py s10m_c3 case=joint b=0.2 G=30 L=12 rhob=2 g=0.25 T=1.6 Om=.2 wide=2.5 h=0.4 H=0.2 dt=0.02 rg=3 , case=joint b=0.2 G=30 L=12 rhob=2 g=0.25 T=1.6 Om=.2 wide=2.5 h=0.5 H=0.2 dt=0.02 rg=3
s10h_n3	python cs.py s10h_n3 case=joint b=0.2 G=30 L=12 rhob=8 g=0.07 T=1.6 Om=.2 wide=2.5 h=0.2 H=0.2 dt=0.02 rg=3
s10h_c3	python cs.py s10h_c3 case=joint b=0.2 G=30 L=12 rhob=8 g=0.07 T=1.6 Om=.2 wide=2.5 h=0.4 H=0.2 dt=0.02 rg=3 , case=joint b=0.2 G=30 L=12 rhob=8 g=0.07 T=1.6 Om=.2 wide=2.5 h=0.5 H=0.2 dt=0.02 rg=3
s20l_n3	python cs.py s20l_n3 case=joint b=0.1 G=100 L=8 rhob=0.3 g=1.4 T=1.6 Om=.2 wide=1.6 h=0.1 H=0.1 dt=0.02 rg=3
s20l_c3	python cs.py s20l_c3 case=joint b=0.1 G=100 L=8 rhob=0.3 g=1.4 T=1.6 Om=.2 wide=1.6 h=0.2 H=0.1 dt=0.02 rg=3 , case=joint b=0.1 G=100 L=8 rhob=0.3 g=1.4 T=1.6 Om=.2 wide=1.6 h=0.5 H=0.1 dt=0.02 rg=3
s20m_n3	python cs.py s20m_n3 case=joint b=0.1 G=100 L=8 rhob=2 g=0.2 T=1.6 Om=.2 wide=1.6 h=0.1 H=0.1 dt=0.02 rg=3
s20m_c3	python cs.py s20m_c3 case=joint b=0.1 G=100 L=8 rhob=2 g=0.2 T=1.6 Om=.2 wide=1.6 h=0.2 H=0.1 dt=0.02 rg=3 , case=joint b=0.1 G=100 L=8 rhob=2 g=0.2 T=1.6 Om=.2 wide=1.6 h=0.5 H=0.1 dt=0.02 rg=3
s20h_n3	python cs.py s20h_n3 case=joint b=0.1 G=100 L=8 rhob=8 g=0.06 T=1.6 Om=.2 wide=1.6 h=0.1 H=0.1 dt=0.02 rg=3
s20h_c3	python cs.py s20h_c3 case=joint b=0.1 G=100 L=8 rhob=8 g=0.06 T=1.6 Om=.2 wide=1.6 h=0.2 H=0.1 dt=0.02 rg=3 , case=joint b=0.1 G=100 L=8 rhob=8 g=0.06 T=1.6 Om=.2 wide=1.6 h=0.5 H=0.1 dt=0.02 rg=3
s40l_n3	python cs.py s40l_n3 case=joint b=0.05 G=400 L=6 rhob=0.3 g=2.5 T=0.8 Om=.2 wide=0.57 h=0.05 asp=2 ny=2 dt=0.02 rg=3
s40l_c3	python cs.py s40l_c3 case=joint b=0.05 G=400 L=6 rhob=0.3 g=2.5 T=0.8 Om=.2 wide=0.57 h=0.1 asp=2 ny=2 dt=0.02 rg=3 , case=joint b=0.05 G=400 L=6 rhob=0.3 g=2.5 T=0.8 Om=.2 wide=0.57 h=0.5 asp=2 ny=2 dt=0.02 rg=3
s40m_n3	python cs.py s40m_n3 case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 h=0.05 asp=2 ny=2 dt=0.02 rg=3
s40m_c3	python cs.py s40m_c3 case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 h=0.1 asp=2 ny=2 dt=0.02 rg=3 , case=joint b=0.05 G=400 L=6 rhob=2 g=0.35 T=0.8 Om=.2 wide=0.57 h=0.5 asp=2 ny=2 dt=0.02 rg=3
s40h_n3	python cs.py s40h_n3 case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 h=0.05 asp=2 ny=2 dt=0.02 rg=3
s40h_c3	python cs.py s40h_c3 case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 h=0.1 asp=2 ny=2 dt=0.02 rg=3 , case=joint b=0.05 G=400 L=6 rhob=8 g=0.09 T=0.8 Om=.2 wide=0.57 h=0.5 asp=2 ny=2 dt=0.02 rg=3
o25_n3	python cs.py o25_n3 case=joint rhob=2 b=.25 G=40 g=.15 Om=.5 h=0.25 H=0.25 dt=0.02 rg=3
o25_c3	python cs.py o25_c3 case=joint rhob=2 b=.25 G=40 g=.15 Om=.5 h=0.5 H=0.25 dt=0.02 rg=3
o15_n3	python cs.py o15_n3 case=joint rhob=2 b=.15 G=100 g=.1 Om=.5 h=0.15 H=0.15 dt=0.02 rg=3
o15_c3	python cs.py o15_c3 case=joint rhob=2 b=.15 G=100 g=.1 Om=.5 h=0.3 H=0.15 dt=0.02 rg=3 , case=joint rhob=2 b=.15 G=100 g=.1 Om=.5 h=0.5 H=0.15 dt=0.02 rg=3
t10l_n3	python cs.py t10l_n3 case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 T=4 w=1 ex=1 h=0.2 H=0.2 dt=0.04 rg=3
t10l_c3	python cs.py t10l_c3 case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 T=4 w=1 ex=1 h=0.4 H=0.2 dt=0.04 rg=3 , case=tail b=.2 G=150 rhob=.5 mu=.02 sw=.1 T=4 w=1 ex=1 h=0.5 H=0.2 dt=0.04 rg=3
t10h_n3	python cs.py t10h_n3 case=tail b=.2 G=150 rhob=5 mu=.01 sw=.1 T=5 w=1 ex=1 h=0.2 H=0.2 dt=0.04 rg=3
t10h_c3	python cs.py t10h_c3 case=tail b=.2 G=150 rhob=5 mu=.01 sw=.1 T=5 w=1 ex=1 h=0.4 H=0.2 dt=0.04 rg=3 , case=tail b=.2 G=150 rhob=5 mu=.01 sw=.1 T=5 w=1 ex=1 h=0.5 H=0.2 dt=0.04 rg=3
t20h_n3	python cs.py t20h_n3 case=tail b=.1 G=600 rhob=5 mu=.01 sw=.05 T=4 w=1 L=8 wide=1.5 ex=1 h=0.1 H=0.1 dt=0.04 rg=3
t20h_c3	python cs.py t20h_c3 case=tail b=.1 G=600 rhob=5 mu=.01 sw=.05 T=4 w=1 L=8 wide=1.5 ex=1 h=0.2 H=0.1 dt=0.04 rg=3 , case=tail b=.1 G=600 rhob=5 mu=.01 sw=.05 T=4 w=1 L=8 wide=1.5 ex=1 h=0.5 H=0.1 dt=0.04 rg=3
t20l_n3	python cs.py t20l_n3 case=tail b=.1 G=600 rhob=.5 mu=.02 sw=.05 T=3 w=1 L=8 wide=1.5 ex=1 h=0.1 H=0.1 dt=0.04 rg=3
t20l_c3	python cs.py t20l_c3 case=tail b=.1 G=600 rhob=.5 mu=.02 sw=.05 T=3 w=1 L=8 wide=1.5 ex=1 h=0.2 H=0.1 dt=0.04 rg=3 , case=tail b=.1 G=600 rhob=.5 mu=.02 sw=.05 T=3 w=1 L=8 wide=1.5 ex=1 h=0.5 H=0.1 dt=0.04 rg=3
t40h_n3	python cs.py t40h_n3 case=tail b=.05 G=2000 rhob=8 mu=.01 sw=.03 T=2 w=1 L=6 wide=.9 ex=1 h=0.05 asp=2 ny=2 dt=0.04 rg=3
t40h_c3	python cs.py t40h_c3 case=tail b=.05 G=2000 rhob=8 mu=.01 sw=.03 T=2 w=1 L=6 wide=.9 ex=1 h=0.1 asp=2 ny=2 dt=0.04 rg=3 , case=tail b=.05 G=2000 rhob=8 mu=.01 sw=.03 T=2 w=1 L=6 wide=.9 ex=1 h=0.5 asp=2 ny=2 dt=0.04 rg=3
js20_n3	python cs.py js20_n3 case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=0.1 H=0.1 dt=0.02 rg=3
js20_c3	python cs.py js20_c3 case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=0.2 H=0.1 dt=0.02 rg=3 , case=joint b=.1 w=.3 ratio=1e4 G=30 rhob=2 g=.1 L=8 Om=.2 wide=1.6 h=0.5 H=0.1 dt=0.02 rg=3
sw15_n3	python cs.py sw15_n3 case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 Om=.2 h=0.15 H=0.15 dt=0.02 rg=3
sw15_c3	python cs.py sw15_c3 case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 Om=.2 h=0.3 H=0.15 dt=0.02 rg=3 , case=swim b=.15 w=.4 ratio=1e4 G=30 rhob=1 tau=.05 per=1.6 Om=.2 h=0.5 H=0.15 dt=0.02 rg=3
jc_c3	python cs.py jc_c3 case=joint a=2.223 b=.712 w=.401 mu=.055 rhob=4.862 G=.708 g=.18 ratio=1e8 h=0.5 H=0.712 dt=0.02 rg=3
jc_f	python cs.py jc_f case=joint a=2.223 b=.712 w=.401 mu=.055 rhob=4.862 G=.708 g=.18 ratio=1e8 h=0.5 H=0.356 dt=0.02 el=3
