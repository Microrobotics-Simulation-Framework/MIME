r1_100_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-1-None-0 pay=0 ct=1e-7 tag=r1_100_p0
r1_100_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-1-None-0 pay=1e-6 ct=1e-7 tag=r1_100_p6
r1_1e4_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-1e4-0.1-1-None-0 pay=0 ct=1e-7 tag=r1_1e4_p0
r1_1e4_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-1e4-0.1-1-None-0 pay=1e-6 ct=1e-7 tag=r1_1e4_p6
r07_100_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-0.7-None-0 pay=0 ct=1e-7 tag=r07_100_p0
r07_100_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py roll-100-0.1-0.7-None-0 pay=1e-6 ct=1e-7 tag=r07_100_p6
r3_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py sheet-100-0.1-3.0-None-0 pay=1e-6 ct=1e-7 tag=r3_p6
m60_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 pay=1e-6 every=4 T=1.2 tag=m60_p6
m100_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=100 pay=1e-6 every=4 T=1.2 tag=m100_p6
m60_p5	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 pay=1e-5 every=4 T=1.2 tag=m60_p5
m60_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 pay=0 every=4 T=1.2 tag=m60_p0
m25_p0	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=25 pay=0 every=4 T=1.2 tag=m25_p0
m25_p6	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=25 pay=1e-6 every=4 T=1.2 tag=m25_p6
m60_half	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore run3.py block "near=(.15,)" n=4 f0=60 pay=1e-6 dt=.025 every=4 T=1. tag=m60_half
