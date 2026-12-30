t0	python truth2.py slow slow_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py slow slow_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t1	python truth2.py mid mid_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py mid mid_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625 && python truth2.py planted planted_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125
t2	python truth2.py dense dense_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py dense dense_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t3	python truth2.py pair pair_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py pair pair_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t4	python truth2.py pair_dense pair_dense_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.0125 && python truth2.py pair_dense pair_dense_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.00625
t5	python truth2.py swim swim_A.json k=3 hout=.6 hface=.2 hedge=.04 dt=.00625 && python truth2.py swim swim_B.json k=4 hout=.5 hface=.15 hedge=.02 dt=.003125 && python truth2.py swim swim_H.json headG=1000 k=3 hout=.6 hface=.2 hedge=.04 dt=.00625
