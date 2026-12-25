x0	for k in 0 -1; do SKIP=$k BOTH=0 LIMIT=120 timeout 1500 python -W ignore run.py out y:0.03:1:0 none lean,.1,2,.1; done; true
x1	for k in -1 -2; do SKIP=$k BOTH=0 LIMIT=120 timeout 1500 python -W ignore run.py out y:0.003:2:0 none lean,.1,2,.1; done; true
x2	for k in 0 -1; do SKIP=$k BOTH=0 LIMIT=60 timeout 1500 python -W ignore run.py out B:0 none lean,.1,2,.1; done; true
x3	for k in 0 -1; do SKIP=$k BOTH=0 LIMIT=60 timeout 1500 python -W ignore run.py out B:1 none lean,.1,2,.1; done; true
