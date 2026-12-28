lea1	python sw.py scene=lea r=S,R,D,1,.25,.0625,.015625 rho=1,10 dt=.1,.05
lea2	python sw.py scene=lea r=S,R,D,1,.25,.0625,.015625 rho=100,1000 dt=.1,.05
lea3	python sw.py scene=lea r=S,R,D,1,.25,.0625,.015625 rho=100,1000 dt=.025
lea4	python sw.py scene=lea r=R,D,1,.25,.0625 rho=100,1000 dt=.0125
num	python sw.py scene=lea r=1,.0625 rho=100,1000 dt=.05 trace=num
half	python sw.py scene=lea r=R,.25 rho=100,1000 dt=.05 h=.5
frb2	python sw.py scene=frb r=S,R,D,1,.25,.0625,.015625 rho=100,1000 dt=.1,.05
frb3	python sw.py scene=frb r=S,R,D,1,.25,.0625,.015625 rho=1,100,1000 dt=.025
frb4	python sw.py scene=frb r=R,D,1,.25,.0625 rho=100,1000 dt=.0125
frp2	python sw.py scene=frp r=S,R,D,1,.25,.0625,.015625 rho=100,1000 dt=.1,.05
frp3	python sw.py scene=frp r=S,R,D,1,.25,.0625,.015625 rho=1,100,1000 dt=.025
sud2	python sw.py scene=sud r=S,R,D,1,.25,.0625 rho=1,100,1000 dt=.05,.025 every=1
st2	python sw.py scene=st2 r=S,R,D,1,.25,.0625 rho=1,100,1000 dt=.05 every=1
spd2	python sw.py scene=spd r=S,R,D,1,.25,.0625 rho=1,100,1000 dt=.05 every=1
cor2	python sw.py scene=frb corr=0 r=.25,.0625 rho=100,1000 dt=.1,.05,.025
