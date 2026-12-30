r8rnd-v1	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st rho=1000 dt=.05 lm=.0046875 look=.785:0:0 nq=8 fac=2 && python sw.py scene=rnd_r0_st,rnd_r12_st rho=1000 dt=.0125 lm=.01875 look=.785:0:0 nq=8 fac=2
r8rnd-v2	python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st rho=1000 dt=.05 look=.785:0:0 e=.0625,.5 nq=8 fac=2 && python sw.py scene=rnd_r100_st,rnd_r12_st,rnd_r0_st rho=1000 dt=.05 look=.785:0:0 rule=D nq=8 fac=2
r8rnd-v3	python sw.py scene=rnd_r0_st,rnd_r12_st rho=1000 dt=.0125 h=.5 look=.785:0:0 nq=8 fac=2
r8rnd-v4	python sw.py scene=rnd_r0_st rho=1000 dt=.00625 look=.785:0:0 nq=8 fac=2 && python sw.py scene=rnd_r0_tu rho=1000 dt=.0125 look=0:0:0,.785:0:0 nq=8 fac=2
