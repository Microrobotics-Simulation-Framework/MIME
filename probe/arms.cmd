f1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=8 more=2 "ways=asis:deep0;order:order;still:still" tag=f_fork1
f2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=8 more=2 "ways=cut:deep5;lift12:lift1e-12;lift8:lift1e-8;price:price1e-5" tag=f_fork2
cd1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 deep=5 tag=c_cut1
cd2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 deep=5 tag=c_cut2
fd1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=20 look=0 deep=5 tag=f_cut1
fd2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=20 look=0 deep=5 tag=f_cut2
b	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py base "near=(.15,)" n=4 at=6 more=2 "ways=asis:deep0;tip:blind.49;gone:blind.45" tag=c_blind
s	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "z=[1.24,1.23,1.22,1.215,1.21,1.205,1.2,1.195,1.19,1.18]" tag=f_still
sc	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 "z=[1.24,1.23,1.22,1.215,1.21,1.205,1.2,1.195,1.19,1.18]" tag=c_still
sl	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 tilt=0. "z=[.95,.94,.93,.92,.91]" tag=c_level
so	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore still.py "near=(.15,)" n=4 "z=[3.,3.13,3.31]" tag=c_open
