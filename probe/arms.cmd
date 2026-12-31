r10met-to-strand	python told.py strand gap=.01 rule=trg,end dt=.05,.025,.0125
r10met-to-strand6	python told.py strand gap=.01 rule=trg dt=.00625
r10met-to-three	python told.py three gap=.01 rule=trg dt=.05,.025
r10met-to-pair	python told.py pair rule=trg,end dt=.05,.025
r10met-g-obl	python meet.py scene=obl rule=trg v=1 dt=.05 && python meet.py scene=obl rule=trg v=1 dt=.1 && python meet.py scene=obl rule=trg v=1 dt=.1 rho=1000
r10met-g-obl-h	python meet.py scene=obl rule=trg v=1 dt=.05 rho=1000 && python meet.py scene=obl rule=trg v=1 dt=.025 rho=1000
r10met-g-obl-h12	python meet.py scene=obl rule=trg v=1 dt=.0125 rho=1000
r10met-g-wall	python meet.py scene=wall rule=trg v=1 dt=.1 && python meet.py scene=wall rule=trg v=1 dt=.05 && python meet.py scene=wall rule=trg v=1 dt=.025 && python meet.py scene=wall rule=trg v=1 dt=.05 rho=1000 && python meet.py scene=wall rule=trg v=1 dt=.1 rho=1000
r10met-g-eq	python meet.py scene=eq rule=trg v=1 dt=.1 && python meet.py scene=eq rule=trg v=1 dt=.05 && python meet.py scene=eq rule=trg v=1 dt=.1 rho=1000 && python meet.py scene=eq rule=trg v=1 dt=.05 rho=1000
r10met-g-h	python meet.py rule=trg v=1 dt=.1 rho=1000 && python meet.py rule=trg v=1 dt=.025 rho=1000
r10met-g-two	python meet.py rule=trg v=1 dt=.05 two=1 && python meet.py rule=trg v=1 dt=.05 rho=1000 two=1
r10met-g-grad	python grad.py rule=trg at=3 && python grad.py rule=trg at=5 && python grad.py rule=trg at=3 rho=1000
r10met-g-two-end	python meet.py rule=end v=1 dt=.05 rho=1000 two=1
