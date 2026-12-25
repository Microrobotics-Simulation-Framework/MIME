c0	timeout 3300 python run.py f:1 f:29 m:b:12:3 --maps face,cell --modes wet --cutref 1; timeout 1500 python run.py f:1 f:29 --maps face --modes wet --cutref 1 --tol 1e-12
c1	timeout 3300 python run.py f:16 f:30 f:18 --maps face,cell --modes wet --cutref 1; timeout 1500 python run.py f:16 f:30 --maps face --modes wet --cutref 1 --tol 1e-12
c2	timeout 3300 python run.py f:20 f:31 f:0 --maps face,cell --modes wet --cutref 1; timeout 1500 python run.py f:20 f:31 --maps face --modes wet --cutref 1 --tol 1e-12
