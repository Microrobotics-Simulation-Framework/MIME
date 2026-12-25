j1a	timeout 1500 python -W ignore mem.py out th:W:0.1:0 new --live; timeout 1500 python -W ignore mem.py out th:W:0.1:0 old --live; timeout 1500 python -W ignore mem.py out th:W:0.1:1 new --live; true
j1b	timeout 2500 python -W ignore mem.py out th:W:0.1:1 old --live; true
j1c	timeout 3000 python -W ignore mem.py out th:W:0.1:2 new --live; true
j01a	timeout 1500 python -W ignore mem.py out th:W:0.01:0 new --live; timeout 1500 python -W ignore mem.py out th:W:0.01:1 new --live; true
j01c	timeout 3000 python -W ignore mem.py out th:W:0.01:2 new --live; true
