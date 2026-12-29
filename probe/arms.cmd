d1a	python -W ignore clw.py out.jsonl q=1.6,noise=0 rr:1e-3:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-14 rr:1e-3:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-13 rr:1e-3:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-12 rr:1e-3:100:1e4:0
d2a	python -W ignore clw.py out.jsonl q=1.6,delta=1e-11 rr:1e-3:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,delta=1e-13 rr:1e-3:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,delta=1e-14 rr:1e-3:100:1e4:0
d1b	python -W ignore clw.py out.jsonl q=1.6,noise=0 rr:1e-5:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-14 rr:1e-5:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-13 rr:1e-5:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,noise=1e-12 rr:1e-5:100:1e4:0
d2b	python -W ignore clw.py out.jsonl q=1.6,delta=1e-11 rr:1e-5:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,delta=1e-13 rr:1e-5:100:1e4:0 ; python -W ignore clw.py out.jsonl q=1.6,delta=1e-14 rr:1e-5:100:1e4:0
L0	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:1e-2:100:1e4:0
L1	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:3e-3:100:1e4:0
L2	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:1e-3:100:1e4:0
L3	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:3e-4:100:1e4:0
L4	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:1e-4:100:1e4:0
L5	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:1e-5:100:1e4:0
L6	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 rr:1e-6:100:1e4:0
M00	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 dfl:1e-3:100
M01	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 dfl:1e-5:100
M10	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 duo:1e-3:100:1e3:.5
M11	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 duo:1e-5:100:1e3:.5
M20	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 wave:1e-3:100:1e3:.05
M21	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 wave:1e-5:100:1e3:.05
M30	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 wedge:1e-3:100:1e4:.1
M31	python -W ignore clw.py out.jsonl q=1.6/1.2,law=.003/0+.003/100+.003/1e4+.001/100+.001/1e4 wedge:1e-5:100:1e4:.1
