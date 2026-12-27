r6s_0	python qs2.py n=8,16 phys='[[[3,3,0.1],[5,5,0.6]]]' o=0.137 wall=cut D=1000 ds=3 film=elim mode=4 arms=n,c m=5
r6s_1	python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[8]' fac=long 'phi=[1]' m=4 hp=0.5 'o=[0.137,0.137,0.137]'
r6s_2	python -W ignore q3.py o.jsonl scene=ball 'n=[6,12]' fac=long,room,cut 'phi=[1,0]' m=5 small=90 && python -W ignore q3.py o.jsonl scene=ball 'n=[12]' fac=long 'phi=[0]' m=6 small=140
r6s_3	python -W ignore q3.py o.jsonl scene=box 'body=[1.0,1.0,1.0]' gap=0.5 cx=3.5 'n=[16]' fac=long 'phi=[1,0]' m=4 'o=[0.137,0.29,0.41]'
r6s_4	python -W ignore q3.py o.jsonl scene=box gap=0.01 'n=[8,16]' fac=long 'phi=[1]' m=4 'o=[0.137,0.29,0.41]'
r6s_5	python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[8]' fac=long 'phi=[1]' m=4 'o=[[0.37,0.21,0.13],[0.6,0.8,0.35],[0.5,0.05,0.7],[0.9,0.45,0.537],[0.25,0.66,0.92]]'
r6s_6	python -W ignore q3.py o.jsonl scene=box gap=0.1 'n=[12]' fac=long 'phi=[1]' m=4 'o=[[0.137,0.137,0.137],[0.37,0.21,0.13],[0.6,0.8,0.35]]'
