s3_1e4_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py sheet-10000-0.1-3.0-None-0 pay=0 ct=1e-7 tag=s3_1e4_p0
s3_1e4_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py sheet-10000-0.1-3.0-None-0 pay=1e-6 ct=1e-7 tag=s3_1e4_p6
h1_1e4_m	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-1e4-0.1-1-None-0 pay=0 h=.5 "near=(.025,.075)" mh=.36 ct=1e-7 tag=h1_1e4_m
