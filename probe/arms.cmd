t0	python truth2.py slow slow_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py slow slow_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t1	python truth2.py pair pair_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py pair pair_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t2	python truth2.py pair_dense pair_dense_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py pair_dense pair_dense_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
