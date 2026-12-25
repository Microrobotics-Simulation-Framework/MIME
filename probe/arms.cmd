u1	NQ=6 python -W ignore rimrun.py g1L4b.json 0.1 4 0.5 1; for z in 1 2 3; do NQ=6 python -W ignore rimrun.py g1L4bz$z.json 0.1 4 0.5 1 $z; done
u2	NQ=6 python -W ignore rimrun.py g1L3b.json 0.1 3 0.5 1; for z in 1 2 3 4 5; do NQ=6 python -W ignore rimrun.py g1L3bz$z.json 0.1 3 0.5 1 $z; done
u3	for z in 1 2 3; do NQ=6 python -W ignore rimrun.py g01L5bz$z.json 0.01 5 0.5 1 $z; done
u4	NQ=6 python -W ignore rimrun.py g01L5b0.json 0.01 5 0.5 0; NQ=6 python -W ignore rimrun.py g1L4b0.json 0.1 4 0.5 0
u5	NQ=6 python -W ignore rimrun.py g03L4b.json 0.03 4 0.5 1; NQ=6 python -W ignore rimrun.py g03L5b.json 0.03 5 0.5 1
u6	NQ=6 python -W ignore rimrun.py g003L6b.json 0.003 6 0.5 1
u7	NQ=6 python -W ignore rimrun.py g003L7b.json 0.003 7 0.5 1
u8	NQ=6 python -W ignore rimrun.py g1L6b.json 0.1 6 0.5 3
