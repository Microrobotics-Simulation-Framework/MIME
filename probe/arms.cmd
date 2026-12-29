map5	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 lam=1e-5 tag=c_lam5
map7	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 lam=1e-7 tag=c_lam7
stiff	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 G=10000. tag=c_stiff
asis	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 tag=c_asis
