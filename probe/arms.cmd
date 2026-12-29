ra	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=4 nr=4 mh=.33 ct=3e-6 tag=ra
rb	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=4 nr=4 mh=.33 ct=1e-2 tag=rb
rc	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=6 nr=6 mh=.33 ct=1e-4 tag=rc
rd	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=4 nr=4 mh=.4 ct=1e-4 tag=rd
re	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=4 nr=4 mh=.33 ct=1e-4 "at=(.31,0,.23)" tag=re
rf	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py s01 G=1e5 T=1 "near=(.15,)" n=4 nr=4 ct=1e-2 tag=rf
