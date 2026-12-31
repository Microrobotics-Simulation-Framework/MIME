r10psh-m-off05	python meet.py scene=meetoff rule=swg conv=tie mode=loose tol=1e-3 v=1 T=1 dt=.05
r10psh-m-offt05	python meet.py scene=meetoff rule=trg conv=tie mode=loose tol=1e-3 v=1 T=1 dt=.05
r10psh-m-offe05	python meet.py scene=meetoff rule=end conv=tie mode=loose tol=1e-3 v=1 T=1 dt=.05
r10psh-m-offh05	python meet.py scene=meetoff rule=swg conv=tie mode=loose tol=1e-3 v=1 T=.7 dt=.05 rho=1000
r10psh-m-offh025	python meet.py scene=meetoff rule=swg conv=tie mode=loose tol=1e-3 v=1 T=.7 dt=.025 rho=1000
r10psh-m-meeth05	python meet.py scene=meet rule=swg conv=tie mode=loose tol=1e-3 v=1 T=.6 dt=.05 rho=1000
r10psh-m-meeth025	python meet.py scene=meet rule=swg conv=tie mode=loose tol=1e-3 v=1 T=.6 dt=.025 rho=1000
r10psh-m-oblh025	python meet.py scene=obl rule=swg conv=tie mode=loose tol=1e-3 v=1 T=.7 dt=.025 rho=1000
