r8rnd-xlst	python sw.py scene=rnd_r0_st rho=1000,100 dt=.05 look=0:0:0,.785:0:0 nq=10 fac=.7 lad=,1
r8rnd-xltu	python sw.py scene=rnd_r0_tu rho=1000,100 dt=.05 look=0:0:0,.785:0:0 nq=10 fac=.7 lad=,1
r8rnd-xm	python sw.py scene=rnd_r0_st,rnd_r0_tu rho=1000 dt=.05 look=0:0:0,.785:0:0 nq=10 fac=.7 lad=4_8 at=mid lr=6
r8rnd-xd	python sw.py scene=rnd_r100_st,rnd_r25_st,rnd_r0_st,rnd_s8_st rho=1000 dt=.025 look=0:0:0,.785:0:0 nq=8 fac=2
r8rnd-xb	python sw.py scene=rnd_r100_st,rnd_r100_tu rho=1000 dt=.05 look=0:0:0 nq=8 fac=2 ratio=2 && python sw.py scene=rnd_r100_st,rnd_r100_tu rho=1000 dt=.05 look=0:0:0 nq=8 fac=2 reach=3 && python sw.py scene=rnd_r100_st,rnd_r100_tu rho=1000 dt=.05 look=0:0:0 nq=8 fac=2 off=0:0,.5:.5 && python sw.py scene=rnd_r100_st,rnd_r100_tu rho=1000 dt=.05 look=0:0:0 nq=8 fac=2 nk=5
