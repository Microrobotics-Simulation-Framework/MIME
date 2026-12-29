pl	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 "up=(0,0,2.)" at=5 look=0 more=3 "ways=asis:deep0;plane:plane2." tag=c_plane
stf	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 G=10000. deep=5 tag=c_stiffcut
m5c	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=20 look=0 lam=1e-5 deep=5 tag=c_lam5cut
w15	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall15 "near=(.15,)" n=4 at=20 look=0 tag=c_w15
w15c	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall15 "near=(.15,)" n=4 at=20 look=0 deep=5 tag=c_w15cut
