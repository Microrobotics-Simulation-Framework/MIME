t0	DROP=1e-11 python -W ignore mov.py swim swim_t0.json dt=.05 nodes=11,5
t1	DROP=1e-11 python -W ignore mov.py swim swim_t1.json dt=.05 nodes=31,9
t2	DROP=1e-11 python -W ignore mov.py pair_dense pair_dense_t2.json dt=.05 && DROP=1e-11 python -W ignore mov.py planted planted_t2.json dt=.05
