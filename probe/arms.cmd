r6q3_1	python -W ignore q3.py o.jsonl scene=box 'body=[1.0,1.0,1.0]' gap=0.5 cx=3.5 'n=[8]' fac=long,room 'phi=[1,0]' m=4 'o=[0.137,0.137,0.137]'
r6q3_2	python -W ignore q3.py o.jsonl scene=box 'body=[1.0,1.0,1.0]' gap=0.5 cx=3.5 'n=[8]' fac=long 'phi=[1]' m=6 'o=[0.137,0.137,0.137]'
r6q3_3	python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[8]' fac=long,cut 'phi=[1,0]' m=4 'o=[0.137,0.137,0.137]' && python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[8]' fac=long 'phi=[1]' m=6 'o=[0.137,0.137,0.137]'
r6q3_4	python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[16]' fac=long 'phi=[1]' m=4 'o=[0.137,0.137,0.137]'
r6qs_1	python qs2.py n=8,16 'plate=[[[3,3,0.1],[5,5,0.6]]]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=3 arms=n,c
