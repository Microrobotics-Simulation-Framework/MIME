r8stp-a1	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1
r8stp-a2	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.025 look=.785:0:0 nq=8 fac=2 cov=1
r8stp-a3	python sw.py scene=rnd_r12_tu,rnd_r25_st rho=1000 dt=.05,.025 look=.785:0:0 nq=8 fac=2 cov=1
r8stp-a4	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=100 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1
r8stp-a5	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=100 dt=.025 look=.785:0:0 nq=8 fac=2 cov=1
r8stp-a6	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=100 dt=.025 look=.785:0:0 nq=8 fac=2 cov=0
r8stp-a7	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1 e=.0625
r8stp-a8	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1000 dt=.025 look=.785:0:0 nq=8 fac=2 cov=1 e=.0625
r8stp-a9	python sw.py scene=rnd_r0_tu,rnd_r12_tu rho=1000 dt=.05,.025 look=.785:0:0 nq=8 fac=2 cov=0 e=.0625
r8stp-a10	python sw.py scene=rnd_r12_st,rnd_r0_st,rnd_r0_tu rho=1 dt=.05 look=.785:0:0 nq=8 fac=2 cov=1
