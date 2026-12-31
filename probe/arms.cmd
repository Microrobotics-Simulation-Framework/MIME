r10psh-own-strand	python own.py strand dt=.05,.025
r10psh-own-three	python own.py three dt=.05,.025
r10psh-off-05	python meet.py scene=meetoff rule=swg v=1 T=1 dt=.05
r10psh-off-025	python meet.py scene=meetoff rule=swg v=1 T=.7 dt=.025
r10psh-off-trg	python meet.py scene=meetoff rule=trg v=1 T=1 dt=.05
r10psh-obl-05	python meet.py scene=obl rule=swg v=1 T=.7 dt=.05
r10psh-obl-025	python meet.py scene=obl rule=swg v=1 T=.7 dt=.025
r10psh-obl-end	python meet.py scene=obl rule=swgend v=1 T=.7 dt=.025
r10psh-un-05	python meet.py scene=un rule=swg v=1 T=.6 dt=.05
r10psh-un-h05	python meet.py scene=un rule=swg v=1 T=.6 dt=.05 rho=1000
r10psh-obl-h05	python meet.py scene=obl rule=swg v=1 T=.7 dt=.05 rho=1000
r10psh-meet-trg	python meet.py scene=meet rule=trg v=1 T=1 dt=.05
r10psh-meet-twice	python meet.py scene=meet rule=swgtwice v=1 T=.5 dt=.05
r10psh-meet-025	python meet.py scene=meet rule=swg v=1 T=.7 dt=.025
r10psh-meet-h05	python meet.py scene=meet rule=swg v=1 T=.6 dt=.05 rho=1000
