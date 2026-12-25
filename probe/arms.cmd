b0	python one.py out.jsonl lite:bar,16 lite:bar,16,gap=0.1 lite:bar,16,gap=0.01
b1	python one.py out.jsonl lite:bar,16,gap=0.001 lite:bar,16,gap=0.0001
b2	python one.py out.jsonl lite:bar,16,gap=0.00001 lite:bar,16,gap=0.000001
b3	python one.py out.jsonl lite:bar2,4 lite:bar2,8 lite:bar2,16 lite:disc2,4 lite:disc2,8 lite:disc2,16
b4	python one.py out.jsonl lite:disc,8 lite:disc,8,gap=0.1 lite:disc,8,gap=0.01 lite:disc,16,gap=0.001 lite:bar,8,gap=0.001
b5	python one.py out.jsonl lite:disc,8,rho=0.01,dt=0.001 lite:disc,8,rho=0.0001,dt=0.001 lite:disc,16,rho=0.001,dt=0.001 lite:disc,8,rho=0.0001,dt=10
b6	python one.py out.jsonl lite:disc,8,r=1 lite:disc,4,r=1
b7	python two.py out8.json 8
b8	python two.py out16.json 16
b9	python cont.py c.json 4 8 16
