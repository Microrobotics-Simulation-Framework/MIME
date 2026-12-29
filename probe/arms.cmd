h1_100_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-1-None-0 pay=0 h=.5 "near=(.025,.075)" ct=1e-7 tag=h1_100_p0
h1_1e4_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-1e4-0.1-1-None-0 pay=0 h=.5 "near=(.025,.075)" ct=1e-7 tag=h1_1e4_p0
h07_100_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-0.7-None-0 pay=0 h=.5 "near=(.025,.075)" ct=1e-7 tag=h07_100_p0
m60_p7	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 pay=1e-7 every=4 T=1.2 tag=m60_p7
