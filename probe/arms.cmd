a1	timeout 3400 python -W ignore run.py out y:0.03:1:0 lean,.1,2,.25 lean,.2,2,.25 lean,.3,2,.25 lean,.1,2,.1; true
a2	timeout 3400 python -W ignore run.py out y:0.03:1:0 lean,.1,3,.25 lean,.1,3,.1 lean,.2,3,.25; true
a3	timeout 3400 python -W ignore run.py out y:0.03:1:0 lean,.3,3,.25 lean,.05,3,.1 lean,.2,2,.15; true
b1	timeout 3400 python -W ignore run.py out y:0.003:1:0 lean,.1,2,.25 lean,.2,2,.25 lean,.3,2,.25 lean,.1,2,.1; true
b2	timeout 3400 python -W ignore run.py out y:0.003:1:0 lean,.1,3,.25 lean,.1,3,.1 lean,.2,3,.25; true
b3	timeout 3400 python -W ignore run.py out y:0.003:1:0 lean,.3,3,.25 lean,.05,3,.1 lean,.2,2,.15; true
c1	timeout 3400 python -W ignore run.py out th:cap:0.01:3 none lean,.1,2,.25 lean,.2,2,.25 lean,.1,3,.25 lean,.1,2,.1; true
f1	timeout 1700 python -W ignore run.py out th:fl:0.003:1:5 none lean,.3,2,.1; timeout 3000 python -W ignore run.py out th:cap:0.003:2 none lean,.1,2,.25 lean,.1,3,.25; true
