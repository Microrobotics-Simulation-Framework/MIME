r10psh-w-meet05	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-5 v=1 T=.7 dt=.05
r10psh-w-meet025	python meet.py scene=meet rule=swm conv=tie mode=loose tol=1e-5 v=1 T=.6 dt=.025
r10psh-w-off05	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-3 v=1 T=1 dt=.05
r10psh-w-off025	python meet.py scene=meetoff rule=swm conv=tie mode=loose tol=1e-4 v=1 T=1 dt=.025
r10psh-w-off025bad	python meet.py scene=meetoff rule=swmbad conv=tie mode=loose tol=1e-4 v=1 T=.6 dt=.025
r10psh-w-un025	python meet.py scene=un rule=swm conv=tie mode=loose tol=1e-4 v=1 T=.7 dt=.025
r10psh-w-un025g	python meet.py scene=un rule=swg conv=tie mode=loose tol=1e-4 v=1 T=.7 dt=.025
