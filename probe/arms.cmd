g1	python march.py scene=disc-glide,dt=.05,rho=100,N=32,sn=.015,two=0 > out/g1.txt
g2	python march.py scene=disc-glide,dt=.025,rho=100,N=32,sn=.015,two=0 > out/g2.txt
g3	python march.py scene=disc-glide,dt=.05,rho=100,N=32,sn=.015 > out/g3.txt
g4	python march.py scene=disc-glide,dt=.025,rho=100,N=32,sn=.015 > out/g4.txt
g5	python march.py scene=disc-glide,dt=.05,rho=100,N=64,H=.125,sn=.0075,smax=.1,two=0 > out/g5.txt
g6	python march.py scene=disc-glide,dt=.05,rho=100,N=32,sn=.015,two=0,plant=still > out/g6.txt
g7	python march.py scene=disc-glide,dt=.05,rho=100,N=32,sn=.05,two=0 > out/g7.txt
g8	python march.py scene=disc-glide,dt=.05,rho=1000,N=32,sn=.015 > out/g8.txt
c1	python skin.py kind=wall,gap=.001,a=2000,N=64,H=.125,sn=.0075,smax=.1,var=C,eps=1e-5 kind=wall,gap=.001,a=0,N=64,H=.125,sn=.015,smax=.1,var=C,eps=1e-5 kind=duo,gap=.001,a=2000,N=64,H=.125,sn=.0075,smax=.1,var=C,eps=1e-5 kind=duo,gap=.001,a=0,N=64,H=.125,sn=.015,smax=.1,var=C,eps=1e-5 kind=duo,gap=.001,a=2000,N=64,H=.125,sn=.0075,smax=.1,var=C,eps=2.5e-6 kind=duo,gap=.001,a=0,N=64,H=.125,sn=.015,smax=.1,var=C,eps=2.5e-6 > out/c1.txt
