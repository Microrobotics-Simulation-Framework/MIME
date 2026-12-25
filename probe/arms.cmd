q0	timeout 3300 python run.py f:1 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q1	timeout 3300 python run.py f:16 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q2	timeout 3300 python run.py f:20 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q3	timeout 3300 python run.py f:29 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q4	timeout 3300 python run.py f:30 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q5	timeout 3300 python run.py f:31 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
q6	timeout 3300 python run.py m:b:12:3 --maps face --modes wet,lat --kcut 1e-14 --tol 1e-11
w0	timeout 3300 python run.py b:ed:0:-1e-6 b:ed:0:1e-3 b:ed:0:1e-6 b:ed:0:1e-9 --maps face --modes wet --kcut 1e-14
w1	timeout 3300 python run.py b:ed:1:1e-10 b:po:0:-1e-6 b:po:0:1e-3 b:po:0:1e-6 --maps face --modes wet --kcut 1e-14
w2	timeout 3300 python run.py b:po:0:1e-9 b:po:1:1e-10 b:vi:0:-1e-6 b:vi:0:1e-3 --maps face --modes wet --kcut 1e-14
w3	timeout 3300 python run.py b:vi:0:1e-6 b:vi:0:1e-9 b:vi:1:1e-10 b:vo:0:-1e-6 --maps face --modes wet --kcut 1e-14
w4	timeout 3300 python run.py b:vo:0:1e-3 b:vo:0:1e-6 b:vo:0:1e-9 b:vo:1:1e-10 --maps face --modes wet --kcut 1e-14
w5	timeout 3300 python run.py m:b:0:3 m:b:12:3 m:c:1:4 m:d1:5:3 --maps face --modes wet --kcut 1e-14
w6	timeout 3300 python run.py m:d1:5:5 s:d5s1:3 x:n11 x:n17 --maps face --modes wet --kcut 1e-14
w7	timeout 3300 python run.py x:n19 x:n21 x:n8 x:p14_0.01 --maps face --modes wet --kcut 1e-14
w8	timeout 3300 python run.py x:p7_0.03 x:xe_m6 x:xe_m9 f:0 --maps face --modes wet --kcut 1e-14
w9	timeout 3300 python run.py f:1 f:2 f:3 f:4 --maps face --modes wet --kcut 1e-14
w10	timeout 3300 python run.py f:5 f:6 f:7 f:8 --maps face --modes wet --kcut 1e-14
w11	timeout 3300 python run.py f:9 f:10 f:11 f:12 --maps face --modes wet --kcut 1e-14
w12	timeout 3300 python run.py f:13 f:14 f:15 f:16 --maps face --modes wet --kcut 1e-14
w13	timeout 3300 python run.py f:17 f:18 f:19 f:20 --maps face --modes wet --kcut 1e-14
w14	timeout 3300 python run.py f:21 f:22 f:23 f:24 --maps face --modes wet --kcut 1e-14
w15	timeout 3300 python run.py f:25 f:26 f:27 f:28 --maps face --modes wet --kcut 1e-14
w16	timeout 3300 python run.py f:29 f:30 f:31 f:32 --maps face --modes wet --kcut 1e-14
w17	timeout 3300 python run.py f:33 f:34 f:35 f:36 --maps face --modes wet --kcut 1e-14
w18	timeout 3300 python run.py f:37 f:38 f:39 --maps face --modes wet --kcut 1e-14
um	timeout 3300 python run.py th:u:m:0.3 th:u:m:1e-2 th:u:m:1e-3 th:u:m:1e-4 th:u:m:1e-5 th:u:m:1e-6 th:u:m:1e-8 th:u:m:1e-10 --maps face --modes wet --kcut 1e-14
ue	timeout 3300 python run.py th:u:e:0.3 th:u:e:1e-2 th:u:e:1e-3 th:u:e:1e-4 th:u:e:1e-5 th:u:e:1e-6 th:u:e:1e-8 th:u:e:1e-10 --maps face --modes wet --kcut 1e-14
uv	timeout 3300 python run.py th:u:v:0.3 th:u:v:1e-2 th:u:v:1e-3 th:u:v:1e-4 th:u:v:1e-5 th:u:v:1e-6 th:u:v:1e-8 th:u:v:1e-10 --maps face --modes wet --kcut 1e-14
uf	timeout 3300 python run.py th:u:f:0.3 th:u:f:1e-2 th:u:f:1e-3 th:u:f:1e-4 th:u:f:1e-5 th:u:f:1e-6 th:u:f:1e-8 th:u:f:1e-10 --maps face --modes wet --kcut 1e-14
hm	timeout 3300 python run.py th:h:m:0.3 th:h:m:1e-2 th:h:m:1e-3 th:h:m:1e-4 th:h:m:1e-5 th:h:m:1e-6 th:h:m:1e-8 th:h:m:1e-10 --maps face --modes wet --kcut 1e-14
he	timeout 3300 python run.py th:h:e:0.3 th:h:e:1e-2 th:h:e:1e-3 th:h:e:1e-4 th:h:e:1e-5 th:h:e:1e-6 th:h:e:1e-8 th:h:e:1e-10 --maps face --modes wet --kcut 1e-14
hv	timeout 3300 python run.py th:h:v:0.3 th:h:v:1e-2 th:h:v:1e-3 th:h:v:1e-4 th:h:v:1e-5 th:h:v:1e-6 th:h:v:1e-8 th:h:v:1e-10 --maps face --modes wet --kcut 1e-14
hf	timeout 3300 python run.py th:h:f:0.3 th:h:f:1e-2 th:h:f:1e-3 th:h:f:1e-4 th:h:f:1e-5 th:h:f:1e-6 th:h:f:1e-8 th:h:f:1e-10 --maps face --modes wet --kcut 1e-14
rm	timeout 3300 python run.py th:r:m:0.3 th:r:m:1e-2 th:r:m:1e-3 th:r:m:1e-4 th:r:m:1e-5 th:r:m:1e-6 th:r:m:1e-8 th:r:m:1e-10 --maps face --modes wet --kcut 1e-14
re	timeout 3300 python run.py th:r:e:0.3 th:r:e:1e-2 th:r:e:1e-3 th:r:e:1e-4 th:r:e:1e-5 th:r:e:1e-6 th:r:e:1e-8 th:r:e:1e-10 --maps face --modes wet --kcut 1e-14
rv	timeout 3300 python run.py th:r:v:0.3 th:r:v:1e-2 th:r:v:1e-3 th:r:v:1e-4 th:r:v:1e-5 th:r:v:1e-6 th:r:v:1e-8 th:r:v:1e-10 --maps face --modes wet --kcut 1e-14
rf	timeout 3300 python run.py th:r:f:0.3 th:r:f:1e-2 th:r:f:1e-3 th:r:f:1e-4 th:r:f:1e-5 th:r:f:1e-6 th:r:f:1e-8 th:r:f:1e-10 --maps face --modes wet --kcut 1e-14
tm	timeout 3300 python run.py th:t:m:0.3 th:t:m:1e-2 th:t:m:1e-3 th:t:m:1e-4 th:t:m:1e-5 th:t:m:1e-6 th:t:m:1e-8 th:t:m:1e-10 --maps face --modes wet --kcut 1e-14
te	timeout 3300 python run.py th:t:e:0.3 th:t:e:1e-2 th:t:e:1e-3 th:t:e:1e-4 th:t:e:1e-5 th:t:e:1e-6 th:t:e:1e-8 th:t:e:1e-10 --maps face --modes wet --kcut 1e-14
tv	timeout 3300 python run.py th:t:v:0.3 th:t:v:1e-2 th:t:v:1e-3 th:t:v:1e-4 th:t:v:1e-5 th:t:v:1e-6 th:t:v:1e-8 th:t:v:1e-10 --maps face --modes wet --kcut 1e-14
tf	timeout 3300 python run.py th:t:f:0.3 th:t:f:1e-2 th:t:f:1e-3 th:t:f:1e-4 th:t:f:1e-5 th:t:f:1e-6 th:t:f:1e-8 th:t:f:1e-10 --maps face --modes wet --kcut 1e-14
u2	timeout 3300 python run.py th:u:m:1e-2:1e-2 th:u:m:1e-3:1e-3 th:u:m:1e-4:1e-4 th:u:m:1e-5:1e-5 th:u:m:1e-6:1e-6 th:u:m:1e-8:1e-8 th:u:m:1e-10:1e-10 --maps face --modes wet --kcut 1e-14 --loads lift,forest,loop
h2	timeout 3300 python run.py th:h:m:1e-2:1e-2 th:h:m:1e-3:1e-3 th:h:m:1e-4:1e-4 th:h:m:1e-5:1e-5 th:h:m:1e-6:1e-6 th:h:m:1e-8:1e-8 th:h:m:1e-10:1e-10 --maps face --modes wet --kcut 1e-14 --loads lift,forest,loop
r2	timeout 3300 python run.py th:r:m:1e-2:1e-2 th:r:m:1e-3:1e-3 th:r:m:1e-4:1e-4 th:r:m:1e-5:1e-5 th:r:m:1e-6:1e-6 th:r:m:1e-8:1e-8 th:r:m:1e-10:1e-10 --maps face --modes wet --kcut 1e-14 --loads lift,forest,loop
