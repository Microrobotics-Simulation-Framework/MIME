s0	timeout 3000 python run.py g:r0 f:18 --maps face
s1	timeout 3000 python run.py f:18 --maps face --kcut 1e-13; timeout 3000 python run.py f:18 --maps face --tol 1e-12
