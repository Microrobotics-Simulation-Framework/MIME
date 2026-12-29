s5	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore form.py soft10 h=.5 "near=(.075,)" n=4 tag=soft10_h5
w5	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore form.py wall h=.5 "near=(.075,)" n=4 tag=wall_h5
s3	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore form.py soft10 "near=(.05,.15,.3)" tag=soft10_l3
