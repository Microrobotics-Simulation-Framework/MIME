b1	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=30 tag=find_30
b2	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 tag=find_60
b3	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=100 tag=find_100
f6	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e6 tag=free_1e6
f4	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e4 tag=free_1e4
fc	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e6 "near=(.15,)" n=4 tag=free_1e6_coarse
fd	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py free G=1e6 "near=(.15,)" n=4 dt=.025 T=.6 tag=free_1e6_coarse_half
p1	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" n=4 P=120 reach=2.2 tag=press_120
p2	mkdir -p ref; env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py press "near=(.15,)" n=4 P=240 reach=2.2 tag=press_240
