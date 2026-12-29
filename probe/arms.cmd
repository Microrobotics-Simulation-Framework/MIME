co	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=8 look=0 others=.35 tag=c_others
fo	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=10 look=0 others=.4 tag=f_others
