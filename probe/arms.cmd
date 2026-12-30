r8stp-d1	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1 rule=D
r8stp-d2	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.05 look=.785:0:0 nq=8 fac=2 cov=0 rule=D
r8stp-d3	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.025 look=.785:0:0 nq=8 fac=2 cov=1 rule=D
r8stp-d4	python sw.py scene=rnd_r0_tu,rnd_r100_st T=1.5 rho=3000,1000 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1 rule=D
