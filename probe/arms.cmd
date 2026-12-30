r8rnd-z1	python sw.py scene=rnd_r0_st rho=1000 dt=.0125 look=0:0:0,.785:0:0 nq=8 fac=2 && python sw.py scene=rnd_r12_st,rnd_r12_tu rho=1000 dt=.025 look=0:0:0 nq=8 fac=2
r8rnd-z2	python sw.py scene=rnd_r0_st,rnd_r12_st,rnd_r100_st rho=1000 dt=.025 h=.5 look=0:0:0,.785:0:0 nq=8 fac=2
