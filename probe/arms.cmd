rA	python -W ignore truth9s.py release release_A.json k=3 hout=.5 hface=.12 hedge=.03 dt=.0125 pts=pts1.npy
rB	python -W ignore truth9s.py release release_B.json k=4 hout=.4 hface=.1 hedge=.015 dt=.00625 pts=pts1.npy
dB	python -W ignore truth9s.py dense dense_B.json k=4 hout=.4 hface=.12 hedge=.015 dt=.00625 pts=pts1.npy
hA	python -W ignore truth9s.py hard hard_A.json k=3 hout=.4 hface=.06 hedge=.015 dt=.0125 pts=pts1.npy
hB	python -W ignore truth9s.py hard hard_B.json k=4 hout=.4 hface=.05 hedge=.01 dt=.00625 pts=pts1.npy
