k1	timeout 1500 python -W ignore mem.py out th:W:0.1:1 new --live; timeout 3000 python -W ignore mem.py out th:W:0.1:2 new --live; true
k2	timeout 3000 python -W ignore mem.py out th:W:0.1:2 old --live; true
