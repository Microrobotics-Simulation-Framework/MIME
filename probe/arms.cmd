uf	timeout 3300 python run.py th:u:f:0.3 th:u:f:0.1 th:u:f:1e-2 th:u:f:3e-3 th:u:f:1e-3 th:u:f:1e-4 th:u:f:1e-5 th:u:f:1e-6 th:u:f:1e-8 th:u:f:1e-10 --modes lat,wet
hf	timeout 3300 python run.py th:h:f:0.3 th:h:f:0.1 th:h:f:1e-2 th:h:f:3e-3 th:h:f:1e-3 th:h:f:1e-4 th:h:f:1e-5 th:h:f:1e-6 th:h:f:1e-8 th:h:f:1e-10 --modes lat,wet
rf	timeout 3300 python run.py th:r:f:0.3 th:r:f:0.1 th:r:f:1e-2 th:r:f:3e-3 th:r:f:1e-3 th:r:f:1e-4 th:r:f:1e-5 th:r:f:1e-6 th:r:f:1e-8 th:r:f:1e-10 --modes lat,wet
tf	timeout 3300 python run.py th:t:f:0.3 th:t:f:0.1 th:t:f:1e-2 th:t:f:3e-3 th:t:f:1e-3 th:t:f:1e-4 th:t:f:1e-5 th:t:f:1e-6 th:t:f:1e-8 th:t:f:1e-10 --modes lat,wet
re	timeout 3300 python run.py th:r:e:1e-3 th:r:e:1e-4 th:r:e:1e-5 th:r:e:1e-6 th:r:e:1e-8 th:r:e:1e-10 --maps face --modes lat,wet
rv	timeout 3300 python run.py th:r:v:1e-3 th:r:v:1e-4 th:r:v:1e-5 th:r:v:1e-6 th:r:v:1e-8 th:r:v:1e-10 --maps face --modes lat,wet
te	timeout 3300 python run.py th:t:e:1e-3 th:t:e:1e-4 th:t:e:1e-5 th:t:e:1e-6 th:t:e:1e-8 th:t:e:1e-10 --maps face --modes lat,wet
tv	timeout 3300 python run.py th:t:v:1e-3 th:t:v:1e-4 th:t:v:1e-5 th:t:v:1e-6 th:t:v:1e-8 th:t:v:1e-10 --maps face --modes lat,wet
u2e	timeout 3300 python run.py th:u:m:0.1:0.1 th:u:m:1e-2:1e-2 th:u:m:1e-3:1e-3 th:u:m:1e-4:1e-4 th:u:m:1e-6:1e-6 th:u:m:1e-8:1e-8 th:u:m:1e-10:1e-10
u2w	timeout 3300 python run.py th:u:m:0.05:0.1 th:u:m:0.05:1e-2 th:u:m:0.05:1e-3 th:u:m:0.05:1e-4 th:u:m:0.05:1e-6 th:u:m:0.05:1e-8 th:u:m:0.05:1e-10
h2e	timeout 3300 python run.py th:h:m:0.1:0.1 th:h:m:1e-2:1e-2 th:h:m:1e-3:1e-3 th:h:m:1e-4:1e-4 th:h:m:1e-6:1e-6 th:h:m:1e-8:1e-8 th:h:m:1e-10:1e-10
h2w	timeout 3300 python run.py th:h:m:0.05:0.1 th:h:m:0.05:1e-2 th:h:m:0.05:1e-3 th:h:m:0.05:1e-4 th:h:m:0.05:1e-6 th:h:m:0.05:1e-8 th:h:m:0.05:1e-10
r2e	timeout 3300 python run.py th:r:m:0.1:0.1 th:r:m:1e-2:1e-2 th:r:m:1e-3:1e-3 th:r:m:1e-4:1e-4 th:r:m:1e-6:1e-6 th:r:m:1e-8:1e-8 th:r:m:1e-10:1e-10
r2w	timeout 3300 python run.py th:r:m:0.05:0.1 th:r:m:0.05:1e-2 th:r:m:0.05:1e-3 th:r:m:0.05:1e-4 th:r:m:0.05:1e-6 th:r:m:0.05:1e-8 th:r:m:0.05:1e-10
du	timeout 3300 python run.py th:u:m:0.1:0.06 th:u:m:0.01:0.006 th:u:m:0.001:0.0006 th:u:m:0.0001:6e-05 th:u:m:1e-05:6e-06 th:u:m:1e-06:6e-07 th:u:m:1e-08:6e-09 th:u:m:1e-10:6e-11 --loads lift,forest,short,alone --modes wet --maps face
dh	timeout 3300 python run.py th:h:m:0.1:0.06 th:h:m:0.01:0.006 th:h:m:0.001:0.0006 th:h:m:0.0001:6e-05 th:h:m:1e-05:6e-06 th:h:m:1e-06:6e-07 th:h:m:1e-08:6e-09 th:h:m:1e-10:6e-11 --loads lift,forest,short,alone --modes wet --maps face
dr	timeout 3300 python run.py th:r:m:0.1:0.06 th:r:m:0.01:0.006 th:r:m:0.001:0.0006 th:r:m:0.0001:6e-05 th:r:m:1e-05:6e-06 th:r:m:1e-06:6e-07 th:r:m:1e-08:6e-09 th:r:m:1e-10:6e-11 --loads lift,forest,short,alone --modes wet --maps face
