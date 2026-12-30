r8rnd-y1	python sw.py scene=rnd_r0_st,rnd_s8_st rho=100 dt=.025,.0125 look=0:0:0 nq=8 fac=2 && python sw.py scene=rnd_r0_tu rho=1000 dt=.025 look=0:0:0,.785:0:0,0:.37:.21 nq=8 fac=2
r8rnd-y2	python sw.py scene=rnd_r12_tu,rnd_r25_tu,rnd_r12_st rho=1000 dt=.025 look=.785:0:0 nq=8 fac=2 && python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r25_st,rnd_s8_st rho=1000 dt=.05 look=0:.37:.21 nq=8 fac=2
