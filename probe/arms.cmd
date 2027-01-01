r10psh-y-off05	python meet.py scene=meetoff rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=1 dt=.05
r10psh-y-off025	python meet.py scene=meetoff rule=swm conv=two mode=loose tol=1e-4 halve=3 v=1 T=1 dt=.025
r10psh-y-oblh05	python meet.py scene=obl rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.05 rho=1000
r10psh-y-oblh025	python meet.py scene=obl rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-y-oblh0125	python meet.py scene=obl rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.0125 rho=1000
r10psh-y-offh05	python meet.py scene=meetoff rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.05 rho=1000
r10psh-y-offh025	python meet.py scene=meetoff rule=swm conv=two mode=loose tol=1e-3 halve=3 v=1 T=.7 dt=.025 rho=1000
r10psh-y-meet05	python meet.py scene=meet rule=swm conv=two mode=loose tol=1e-5 halve=3 v=1 T=.7 dt=.05
r10psh-y-offt025	python meet.py scene=meetoff rule=trg conv=two mode=loose tol=1e-4 halve=3 v=1 T=.8 dt=.025
r10psh-y-pairh	python toldc.py pair rho=1000 con=raw,old,tie,two dt=.05,.025
r10psh-y-pair	python toldc.py pair con=two dt=.05,.025 ; python toldc.py glide con=two dt=.05
r10psh-y-strand	python toldc.py strand con=two dt=.05
