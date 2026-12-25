b2_f48	python brig.py b2_f48 a=.17 b=.14 mu=0.0003 rhob=3 rule=TPG spt=60 pin=1 V=0 turns=10 n=48
b2_e48	python brig.py b2_e48 a=.22 b=.09 mu=0.00045 rhob=10 rule=TPG spt=60 pin=1 V=0 turns=10 n=48
b2_f48v	python brig.py b2_f48v a=.17 b=.14 mu=0.0003 rhob=3 rule=TPG spt=60 pin=1 V=.03 turns=2 x0=.37 y0=.37 n=48
b2_12	python brig.py b2_12 a=.17 b=.14 mu=0.0003 rhob=3 rule=TPG spt=60 pin=1 V=0 turns=10 n=12,a=.22 b=.09 mu=0.00045 rhob=10 rule=TPG spt=60 pin=1 V=0 turns=10 n=12
b2_rf	python bref.py b2_rf.json a=.17 b=.14 mu=0.0003 rhob=3 turns=10 V=0 spt=240 nt=96 nr=24 r1=.02
b2_re	python bref.py b2_re.json a=.22 b=.09 mu=0.00045 rhob=10 turns=10 V=0 spt=240 nt=96 nr=24 r1=.02
b2_rv	python bref.py b2_rv.json a=.17 b=.14 mu=0.0003 rhob=3 turns=2 V=.03 spt=240 nt=96 nr=24 r1=.02 x0=.37 y0=.37
b2_z1	python brig.py b2_z1 a=.17 b=.14 mu=0 rhob=3 rule=TPG spt=30 pin=0 V=.05 turns=3,a=.17 b=.14 mu=0 rhob=3 rule=U2G spt=30 pin=0 V=.05 turns=3,a=.22 b=.09 mu=0 rhob=1 rule=TPG spt=60 pin=0 V=.05 turns=2,a=.22 b=.09 mu=0 rhob=1 rule=U2G spt=60 pin=0 V=.05 turns=2
b2_z2	python brig.py b2_z2 a=.17 b=.14 mu=0 rhob=.2 rule=TPG spt=30 pin=0 V=.05 turns=3,a=.17 b=.14 mu=0 rhob=.2 rule=U2G spt=30 pin=0 V=.05 turns=3,a=.17 b=.14 mu=0 rhob=.02 rule=TPG spt=60 pin=0 V=.05 turns=2,a=.22 b=.09 mu=0 rhob=3 rule=TPG spt=60 pin=1 V=.03 turns=2,a=.22 b=.09 mu=0 rhob=3 rule=R1 spt=60 pin=1 V=.03 turns=2
