q1	for n in 4 6 9; do NQ=$n python -W ignore plrun.py g1L0q$n.json 0.1 0; done; for n in 4 6 9; do NQ=$n python -W ignore plrun.py g01L0q$n.json 0.01 0; done
q2	for n in 4 6; do NQ=$n python -W ignore plrun.py g1L1q$n.json 0.1 1; done; for n in 4 6; do NQ=$n python -W ignore plrun.py g01L1q$n.json 0.01 1; done
q3	NQ=6 python -W ignore plrun.py g1L2.json 0.1 2; NQ=6 python -W ignore plrun.py g1L3.json 0.1 3
q4	NQ=6 python -W ignore plrun.py g01L2.json 0.01 2; NQ=6 python -W ignore plrun.py g01L3.json 0.01 3
q5	for z in 11 12; do NQ=6 python -W ignore plrun.py g1z$z.json 0.1 0 $z; done
