n0	timeout 3400 python run.py f:3 f:10 f:18 --maps face,cell
k0	timeout 1700 python run.py f:3 f:10 f:18 --maps face --modes lat --kcut 1e-13; timeout 1700 python run.py f:3 f:10 f:18 --maps face --modes lat,wet --tol 1e-12
n1	timeout 3400 python run.py f:34 b:ed:1:1e-10 b:vi:1:1e-10 --maps face,cell
k1	timeout 1700 python run.py f:34 b:ed:1:1e-10 b:vi:1:1e-10 --maps face --modes lat --kcut 1e-13; timeout 1700 python run.py f:34 b:ed:1:1e-10 b:vi:1:1e-10 --maps face --modes lat,wet --tol 1e-12
n2	timeout 3400 python run.py m:b:0:3 s:d5s1:3 x:p14_0.01 --maps face,cell
k2	timeout 1700 python run.py m:b:0:3 s:d5s1:3 x:p14_0.01 --maps face --modes lat --kcut 1e-13; timeout 1700 python run.py m:b:0:3 s:d5s1:3 x:p14_0.01 --maps face --modes lat,wet --tol 1e-12
p0	timeout 3500 python run.py f:0 f:1 f:2 f:4 f:5 f:6 --maps face
p1	timeout 3500 python run.py f:7 f:8 f:9 f:11 f:12 f:13 --maps face
p2	timeout 3500 python run.py f:14 f:15 f:16 f:17 f:19 f:20 --maps face
p3	timeout 3500 python run.py f:21 f:22 f:23 f:24 f:25 f:26 --maps face
p4	timeout 3500 python run.py f:27 f:28 f:29 f:30 f:31 f:32 --maps face
p5	timeout 3500 python run.py f:33 f:35 f:36 f:37 f:38 f:39 --maps face
p6	timeout 3500 python run.py b:ed:0:-1e-6 b:ed:0:1e-3 b:ed:0:1e-6 b:ed:0:1e-9 b:po:0:-1e-6 b:po:0:1e-3 --maps face
p7	timeout 3500 python run.py b:po:0:1e-6 b:po:0:1e-9 b:po:1:1e-10 b:vi:0:-1e-6 b:vi:0:1e-3 b:vi:0:1e-6 --maps face
p8	timeout 3500 python run.py b:vi:0:1e-9 b:vo:0:-1e-6 b:vo:0:1e-3 b:vo:0:1e-6 b:vo:0:1e-9 b:vo:1:1e-10 --maps face
p9	timeout 3500 python run.py m:b:12:3 m:c:1:4 m:d1:5:3 m:d1:5:5 x:n11 x:n17 --maps face
p10	timeout 3500 python run.py x:n19 x:n21 x:n8 x:p7_0.03 x:xe_m6 x:xe_m9 --maps face
