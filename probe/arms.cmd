n1	python sw.py scene=nbox,npl rho=1000 r=1,.0156 dt=.1 T=1.2 corr=0 trace=num,pull sub=2
n2	python sw.py scene=nbox,npl rho=1000 r=1,.0156 dt=.03 T=.9 corr=0 trace=num,pull
n3	python sw.py scene=nbox rho=1000 r=1,.0156 dt=.05,.025,.0125 T=.6 corr=0 lm=.00625 trace=num,pull
n4	python sw.py scene=lon rho=1000 r=.0156,.25 dt=.03 T=9 trace=pull,num nq=8
