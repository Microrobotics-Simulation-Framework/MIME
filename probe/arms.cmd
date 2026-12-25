y3	timeout 3400 python -W ignore run.py out y:0.3:1:0 none car,.3,2 car,.5,2 car,.3,3; true
y1	timeout 3400 python -W ignore run.py out y:0.1:1:0 car,.3,2 car,.5,2 car,.3,3; true
y03	timeout 3400 python -W ignore run.py out y:0.03:1:0 none car,.3,2 car,.5,2 car,.3,3; true
y01	timeout 3400 python -W ignore run.py out y:0.01:1:0 none car,.3,2 car,.5,2 car,.3,3; true
y003	timeout 3400 python -W ignore run.py out y:0.003:1:0 none car,.3,2 car,.5,2 car,.3,3; true
y001	timeout 3400 python -W ignore run.py out y:0.001:1:0 none car,.3,2 car,.5,2 car,.3,3; true
y003o	timeout 3400 python -W ignore run.py out y:0.003:1:0 car,.1,3 car,.3,2,out opt,.3,2; true
y03h	timeout 3400 python -W ignore run.py out y:0.03:2:0 car,.3,1 car,.5,2 car,.3,3 car,.5,3; true
z1	timeout 3400 python -W ignore run.py out y:0.01:1:1 none car,.3,2 car,.3,3; true
c03	timeout 3400 python -W ignore run.py out th:cap:0.03:1 none car,.3,2 car,.3,3; true
c003	timeout 3400 python -W ignore run.py out th:cap:0.003:2 none car,.3,2 car,.3,3; true
fl	timeout 1700 python -W ignore run.py out th:fl:0.03:1:5 none car,.3,2; timeout 1500 python -W ignore run.py out th:fl:0.003:1:5 none car,.3,2; true
