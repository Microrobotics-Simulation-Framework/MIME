p1	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore push.py h=.5 "near=(.075,)" "K=(0.,.25,.5)"
p2	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore push.py "near=(.05,.15)" n=5 nr=5
p3	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 bash -c 'python -W ignore push.py "K=(.125,.25)"; python -W ignore push.py "half=(2.,1.,.05)" "near=(.05,.15)" G=1e7; python -W ignore push.py "d=(0.,0.,1.)"; python -W ignore push.py n=6 nr=6; python -W ignore push.py "near=(.15,.3,.7)"'
