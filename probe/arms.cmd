a1	python one.py out.jsonl disc,4 disc,8 disc,8,gap=0.1 disc,8,gap=0.01
a2	python one.py out.jsonl disc2,4 disc2,8
a3	python one.py out.jsonl bar,4 bar,8 bar,16
a4	python one.py out.jsonl bar2,4 bar2,8 bar2,16
a5	python one.py out.jsonl bar,16,gap=0.1 bar,16,gap=0.01 bar,16,gap=0.001
a6	python one.py out.jsonl bar,16,gap=0.0001 bar,16,gap=0.00001 bar,16,gap=0.000001
a7	python one.py out.jsonl disc,8,rho=1,dt=0.001 disc,8,rho=0.01,dt=0.001 disc,8,rho=0.0001,dt=0.001 disc,8,rho=0.01 disc,8,rho=0.0001,dt=10
a8	python one.py out.jsonl disc,16,aug_on=0
a9	python one.py out.jsonl disc2,16,aug_on=0
a10	python two.py out4.json 4 && python two.py out8.json 8 && python two.py out16.json 16
a11	python one.py out.jsonl bar,8,gap=0.1 bar,8,gap=0.01 bar,8,gap=0.001 bar,8,gap=0.0001
a12	python one.py out.jsonl disc,16,aug_on=0,gap=0.01
