c1	BOTH=0 timeout 3400 python -W ignore run.py out y:0.1:1:0 none lean,.1,2,.1 lean,.15,2,.1 lean,.2,2,.15; true
c03	BOTH=0 timeout 3400 python -W ignore run.py out y:0.03:1:0 none lean,.1,2,.1 lean,.15,2,.1 lean,.2,2,.15; true
c01	BOTH=0 timeout 3400 python -W ignore run.py out y:0.01:1:0 none lean,.1,2,.1 lean,.15,2,.1 lean,.2,2,.15; true
c003	BOTH=0 timeout 3400 python -W ignore run.py out y:0.003:1:0 none lean,.1,2,.1 lean,.15,2,.1 lean,.2,2,.15; true
c001	BOTH=0 LIMIT=200 timeout 3400 python -W ignore run.py out y:0.001:1:0 none lean,.1,2,.1 lean,.15,2,.1 lean,.2,2,.15; true
d003	BOTH=0 timeout 3400 python -W ignore run.py out y:0.003:1:0 lean,.1,3,.1 lean,.1,2,.05; true
d001	BOTH=0 timeout 3400 python -W ignore run.py out y:0.001:1:0 lean,.1,3,.1 lean,.05,3,.1; true
z1	BOTH=0 timeout 3400 python -W ignore run.py out y:0.01:1:1 none lean,.1,2,.1 lean,.2,2,.15; true
