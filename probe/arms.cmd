r10psh-toldc-a	python toldc.py pair dt=.05,.025 ; python toldc.py glide dt=.05,.025
r10psh-toldc-b	python toldc.py strand dt=.05,.025
r10psh-toldc-c	python toldc.py three dt=.05
r10psh-c-off-trg	python meet.py scene=meetoff rule=trg conv=tie v=1 T=1 dt=.05
r10psh-c-off-trg25	python meet.py scene=meetoff rule=trg conv=tie v=1 T=.8 dt=.025
r10psh-c-off-trg25o	python meet.py scene=meetoff rule=trg conv=old v=1 T=.8 dt=.025
r10psh-c-meet	python meet.py scene=meet rule=swg conv=tie v=1 T=.7 dt=.05
r10psh-c-meet25	python meet.py scene=meet rule=swg conv=tie v=1 T=.6 dt=.025
r10psh-c-offh	python meet.py scene=meetoff rule=swg conv=tie v=1 T=.7 dt=.05 rho=1000
r10psh-c-offh25	python meet.py scene=meetoff rule=swg conv=tie v=1 T=.6 dt=.025 rho=1000
r10psh-c-offh25o	python meet.py scene=meetoff rule=swg conv=old v=1 T=.6 dt=.025 rho=1000
r10psh-c-meeth25	python meet.py scene=meet rule=swg conv=tie v=1 T=.5 dt=.025 rho=1000
