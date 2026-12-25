a1	python t5.py out=o_a1.jsonl plain:1e-1:8 plain:1e-2:8 plain:1e-3:8 plain:1e-5:8 plain:1e-7:8 plain:1e-9:8 plain:1e-12:8 plain:0.3:8 plain:-0.3:8 plain:-1e-3:8 plain:-1e-9:8 plain:0:8
a2	python t5.py out=o_a2.jsonl two:1e-1:8 two:1e-2:8 two:1e-3:8 two:1e-5:8 two:1e-7:8 two:1e-9:8 two:1e-12:8 two:0.3:8 two:-0.3:8 two:-1e-3:8 two:-1e-9:8 two:0:8
a3	python t5.py out=o_a3.jsonl up:1e-1:8 up:1e-2:8 up:1e-3:8 up:1e-5:8 up:1e-7:8 up:1e-9:8 up:1e-12:8 up:0.3:8 up:-0.3:8 up:-1e-3:8 up:-1e-9:8 up:0:8
a4	python t5.py out=o_a4.jsonl plain:1e-4:16 two:1e-4:16 up:1e-4:16 plain:1e-6:16 two:1e-6:16 plain:1e-2:16 two:1e-2:16 plain:-0.3:16 two:-0.3:16
a5	python t5.py out=o_a5.jsonl plain:1e-4:32 two:1e-4:32
a6	python t5.py out=o_a6.jsonl up:1e-4:32 plain:-0.3:32 two:-0.3:32
a7	python t5.py out=o_a7.jsonl strip4:1e-3:8 strip4:1e-5:8 strip4:1e-6:8 strip4:1e-4:16 strip8:1e-4:16 strip16:1e-4:16 saw1:1e-4:8 saw3:1e-4:8 saw1:1e-6:8 saw1:1e-4:16 saw6:1e-4:16
a8	python t5.py out=o_a8.jsonl plain:1e-6:8:sig=1e-3 two:1e-6:8:sig=1e-3 plain:1e-6:8:sig=1e-2 two:1e-6:8:sig=1e-2 plain:1e-6:8:sig=1e-4 two:1e-6:8:sig=1e-4 plain:1e-6:8:sig=1e-6 two:1e-6:8:sig=1e-6 plain:1e-12:8:sig=1e-2 two:1e-12:8:sig=1e-2 plain:1e-3:8:sig=-1e-3 two:1e-3:8:sig=-1e-3 plain:1e-6:8:sig=-1e-3 two:1e-6:8:sig=-1e-3 big:1e-6:8:sig=-1e-3 plain:1e-6:8:sig=-1e-5 two:1e-6:8:sig=-1e-5 big:1e-6:8:sig=-1e-5 big:1e-6:8:sig=1e-6 big:1e-6:8:sig=1e-2
a9	python t5.py out=o_a9.jsonl plain:1e-4:8:half=4 two:1e-4:8:half=4 plain:1e-6:8:half=4 two:1e-6:8:half=4 plain:1e-4:16:half=8 two:1e-4:16:half=8 plain:1e-4:8:half=3 two:1e-4:8:half=3 plain:1e-4:8:half=4.37 two:1e-4:8:half=4.37
a10	python t5.py out=o_a10.jsonl plain:1e-4:8:ny=5 two:1e-4:8:ny=5 plain:1e-4:8:ny=2 two:1e-4:8:ny=2 plain:1e-11:8:scaled=0 plain:1e-12:8:scaled=0 two:1e-11:8:scaled=0 two:1e-12:8:scaled=0 plain:1e-12:8:kcut=0 two:1e-12:8:kcut=0
a11	python t5.py out=o_a11.jsonl big:1e-1:8 big:1e-2:8 big:1e-3:8 big:1e-5:8 big:1e-7:8 big:1e-9:8 big:1e-12:8 big:0.3:8 big:0.6:8 big:0.9:8 big:-0.3:8 big:-1e-3:8 big:-1e-9:8 big:0:8 plain:0.6:8 plain:0.9:8 two:0.6:8 two:0.9:8
a12	python t5.py out=o_a12.jsonl big:1e-4:16 big:1e-6:16 big:-0.3:16 big:1e-4:8:half=4 big:1e-4:8:half=4.37 big:1e-4:8:ny=5 big:1e-4:8:ny=2
a13	python t5.py out=o_a13.jsonl big:1e-4:32 big:-0.3:32
