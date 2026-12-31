r10met-told-strandg	python told.py strand gap=.01 rule=trg,radg,rad,g4g dt=.05,.025
r10met-told-pairg	python told.py pair rule=trg,radg,g4g dt=.05,.025
r10met-trg-f05	python meet.py v=1 rule=trg dt=.05 && python meet.py v=1 rule=trg dt=.1
r10met-trg-f025	python meet.py v=1 rule=trg dt=.025
r10met-trg-h05	python meet.py v=1 rule=trg dt=.05 rho=1000 T=1.2
r10met-radg-f05	python meet.py v=1 rule=radg dt=.05
r10met-radg-h05	python meet.py v=1 rule=radg dt=.05 rho=1000
