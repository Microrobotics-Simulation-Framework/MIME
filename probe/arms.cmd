s2a	python sw.py scene=st2 rho=1,10,100,1000 r=.25,D dt=.05,.025
s2b	python sw.py scene=st2 rho=100,1000 r=.25,D dt=.0125
s5a	python sw.py scene=st05 rho=1,10,100,1000 r=.25,D dt=.05,.025
s5b	python sw.py scene=st05 rho=100,1000 r=.25,D dt=.0125
ss	python sw.py scene=st2,st05 rho=100,1000 r=S dt=.05,.025,.0125
sh2	python sw.py scene=st2 rho=100,1000 r=.25 dt=.05,.025 h=.5
sh5	python sw.py scene=st05 rho=100,1000 r=.25 dt=.05,.025 h=.5
t1	python sw.py scene=spb rho=300,1000 dt=.0125,.00625
t3	python sw.py scene=spb rho=1000 dt=.025 nq=12,20 sub=1,4
t4	python sw.py scene=spb,sud rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96
t5	python sw.py scene=spb rho=1000 r=1,.5,.0625,D dt=.025,.0125
t6	python sw.py scene=spb,sud rho=1000 dt=.025 lm=.0375,.0023,.0006
t7	python sw.py scene=spb,sud rho=1000 dt=.025 reach=1.5,3
t8	python sw.py scene=spb,sud rho=1000 dt=.05 h=.35
u1	python sw.py scene=sud rho=100,1000 dt=.0125,.00625
u3	python sw.py scene=sud rho=1000 dt=.025 nq=12,20 sub=1,4
u8	python sw.py scene=sud rho=1000 dt=.05,.025,.0125 h=.5
d1	python sw.py scene=spd rho=1000 dt=.05
