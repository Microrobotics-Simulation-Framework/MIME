r10met-told-pair	python told.py pair rule=end,trz,radz,rad,g4z dt=.05,.025
r10met-told-strand	python told.py strand gap=.01 rule=end,trz,radz,g4z dt=.05,.025
r10met-told-three	python told.py three gap=.01 rule=end,trz,radz dt=.05,.025
r10met-long-h	python meet.py v=1 rule=radz dt=.05 rho=1000 T=1.6
r10met-long-ht	python meet.py v=1 rule=trz dt=.05 rho=1000 T=1.6
r10met-trz-all	python meet.py scene=eq rule=trz v=1 dt=.05 && python meet.py scene=wall rule=trz v=1 dt=.05 && python meet.py scene=obl rule=trz v=1 dt=.05 && python meet.py scene=eq rule=trz v=1 dt=.05 rho=1000 && python meet.py scene=wall rule=trz v=1 dt=.05 rho=1000 && python meet.py scene=obl rule=trz v=1 dt=.05 rho=1000
