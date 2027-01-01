r10psh-z-off05	python meet.py scene=meetoff rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=1 dt=.05
r10psh-z-off025	python meet.py scene=meetoff rule=swm conv=path mode=loose tol=1e-4 halve=3 v=1 T=1 dt=.025
r10psh-z-oblh05	python meet.py scene=obl rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.05 rho=1000
r10psh-z-oblh025	python meet.py scene=obl rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-z-oblh0125	python meet.py scene=obl rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.0125 rho=1000
r10psh-z-offh05	python meet.py scene=meetoff rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.05 rho=1000
r10psh-z-offh025	python meet.py scene=meetoff rule=swm conv=path mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-z-meet05	python meet.py scene=meet rule=swm conv=path mode=loose tol=1e-5 halve=3 v=1 T=.7 dt=.05
