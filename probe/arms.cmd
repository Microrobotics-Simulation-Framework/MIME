p1	python march.py scene=pair,dt=.05,rho=100,N=32,sn=.015,two=0,T=.9 > out/p1.txt
p2	python march.py scene=pair,dt=.025,rho=100,N=32,sn=.015,two=0,T=.9 > out/p2.txt
p3	python march.py scene=pair,dt=.05,rho=100,N=32,sn=.015,T=.9 > out/p3.txt
p4	python march.py scene=pair,dt=.05,rho=100,N=64,H=.125,sn=.0075,smax=.1,two=0,T=.9 > out/p4.txt
p5	python march.py scene=pair,dt=.05,rho=1000,N=32,sn=.015,two=0,T=.9 > out/p5.txt
