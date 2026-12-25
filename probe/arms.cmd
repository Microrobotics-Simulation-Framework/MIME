lu	timeout 3000 python run.py th:u:m:0.1:0.06 th:u:m:1e-2:6e-3 th:u:m:1e-3:6e-4 th:u:m:1e-4:6e-5 th:u:m:1e-6:6e-7 th:u:m:1e-8:6e-9 th:u:m:1e-10:6e-11 --loads lift,forest,loop --modes wet --maps face
lh	timeout 3000 python run.py th:h:m:0.1:0.06 th:h:m:1e-2:6e-3 th:h:m:1e-3:6e-4 th:h:m:1e-4:6e-5 th:h:m:1e-6:6e-7 th:h:m:1e-8:6e-9 th:h:m:1e-10:6e-11 --loads lift,forest,loop --modes wet --maps face
lr	timeout 3000 python run.py th:r:m:0.1:0.06 th:r:m:1e-2:6e-3 th:r:m:1e-3:6e-4 th:r:m:1e-4:6e-5 th:r:m:1e-6:6e-7 th:r:m:1e-8:6e-9 th:r:m:1e-10:6e-11 --loads lift,forest,loop --modes wet --maps face
k	timeout 3000 python agsk.py r0 --check 0 --loops zg
