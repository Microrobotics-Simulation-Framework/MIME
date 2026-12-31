r10psh-x-off05	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=1 dt=.05
r10psh-x-off025	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-4 halve=3 v=1 T=1 dt=.025
r10psh-x-off0125	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-4 halve=3 v=1 T=1 dt=.0125
r10psh-x-meet05	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-5 halve=3 v=1 T=.7 dt=.05
r10psh-x-meet1	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-5 halve=3 v=1 T=.7 dt=.1
r10psh-x-meeth05	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.6 dt=.05 rho=1000
r10psh-x-meeth025	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.6 dt=.025 rho=1000
r10psh-x-offh05	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-3 halve=4 v=1 T=.7 dt=.05 rho=1000
r10psh-x-offh025	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-x-oblh05	python meet.py scene=obl rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.05 rho=1000
r10psh-x-oblh025	python meet.py scene=obl rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-x-tri	python meet.py scene=tri rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.6 dt=.05
r10psh-x-trig	python meet.py scene=tri rule=swg conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.6 dt=.05
r10psh-x-slide	python meet.py scene=slide rule=swm conv=tie mode=loose tol=1e-3 halve=3 v=1 T=.6 dt=.05
