a1	NQ=6 python -W ignore rimrun.py g1L2.json 0.1 2 1; NQ=6 python -W ignore rimrun.py g1L3.json 0.1 3 1; PLANT=1 NQ=6 python -W ignore rimrun.py plant.json 0.1 2 1
a2	NQ=6 python -W ignore rimrun.py g1L3t1.json 0.1 3 1 1; NQ=6 python -W ignore rimrun.py g1L4t1.json 0.1 4 1 1
a3	NQ=6 python -W ignore rimrun.py g1L4.json 0.1 4 1
a4	NQ=6 python -W ignore rimrun.py g1L5t2.json 0.1 5 1 2
a5	NQ=6 python -W ignore rimrun.py g01L2.json 0.01 2 1; NQ=6 python -W ignore rimrun.py g01L3.json 0.01 3 1
a6	NQ=6 python -W ignore rimrun.py g01L3t1.json 0.01 3 1 1; NQ=6 python -W ignore rimrun.py g01L4t1.json 0.01 4 1 1
a7	NQ=6 python -W ignore rimrun.py g01L5t1.json 0.01 5 1 1
a8	NQ=6 python -W ignore rimrun.py g01L5b.json 0.01 5 0.5 1; NQ=6 python -W ignore rimrun.py g1L3b.json 0.1 3 0.5 1
a9	for z in 1 2; do NQ=6 python -W ignore rimrun.py g1L3z$z.json 0.1 3 1 1 $z; done; for z in 1 2; do NQ=6 python -W ignore rimrun.py g01L4z$z.json 0.01 4 1 1 $z; done
a10	NQ=9 python -W ignore rimrun.py g01L3q9.json 0.01 3 1 1; NQ=9 python -W ignore rimrun.py g1L3q9.json 0.1 3 1 1
a11	NQ=6 python -W ignore rimrun.py g01L6b.json 0.01 6 0.5 1
