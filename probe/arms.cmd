s	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=100 T=.6 ct=1e-7 wit=0 tag=told_straight
t	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py turn G=1e6 rho=100 T=.6 ct=1e-7 wit=0 tag=told_turn
s3	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=100 T=.6 ct=1e-7 wit=0 "near=(.0167,.05,.15)" tag=told_straight_3lines
t3	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py turn G=1e6 rho=100 T=.6 ct=1e-7 wit=0 "near=(.0167,.05,.15)" tag=told_turn_3lines
sh	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=100 T=.6 ct=1e-7 wit=0 h=.5 "near=(.025,.075)" n=4 tag=told_straight_halfcell
th	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py turn G=1e6 rho=100 T=.6 ct=1e-7 wit=0 h=.5 "near=(.025,.075)" n=4 tag=told_turn_halfcell
k	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=100 T=.6 ct=1e-7 wit=0 "near=(.15,)" n=4 tag=told_straight_coarse
k4	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=100 T=.6 ct=1e-7 wit=0 "near=(.15,)" n=4 kap=1e4 tag=told_straight_coarse_kap4
s0	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py straight G=1e6 rho=10 T=.6 ct=1e-7 wit=0 "near=(.15,)" n=4 tag=told_straight_rho10
