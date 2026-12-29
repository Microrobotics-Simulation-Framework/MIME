wo	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py stand10 "at=(.31,0,.23)" "near=(.15,)" n=4 nr=4 tag=wo
k10h	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py half10 per=48 "near=(.15,)" n=4 nr=4 tag=k10h
k10f	env NP=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=4 python -W ignore swim.py half10 tag=k10f
