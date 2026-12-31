r10met-ns-f	python meet.py scene=obl rule=trg v=2 dt=.1
r10met-ns-h	python meet.py scene=obl rule=trg v=2 dt=.0125 rho=1000 T=.3
r10met-ns-e	python meet.py scene=obl rule=end v=2 dt=.05
r10met-ns-e25	python meet.py scene=obl rule=end v=1 dt=.025
r10met-ns-e12	python meet.py scene=obl rule=end v=1 dt=.0125
r10met-ns-g25	python meet.py scene=obl rule=trg v=1 dt=.025
r10met-ns-g12	python meet.py scene=obl rule=trg v=1 dt=.0125
r10met-ns-gtr	python meet.py scene=obl rule=trg v=1 dt=.00625
r10met-ns-long	python meet.py scene=obl rule=trg v=1 dt=.05 T=1.6
