co	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=8 look=0 others=.35 names=0,1,2,3,5 tag=c_deeps
fo	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=10 look=0 others=.4 names=0,1,2,3,5 tag=f_deeps
cg	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall "near=(.15,)" n=4 at=8 look=0 others=.35 names=gpt tag=c_gpt
fg	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore fork.py wall at=10 look=0 others=.4 names=gpt tag=f_gpt
