x0	mkdir -p out && python film2.py out/x0.jsonl g=0.001,1e-4,1e-5,1e-6 h=1,2 arm=LSx shift=1e-4
x1	mkdir -p out && python film2.py out/x1.jsonl g=0.001,1e-4,1e-5,1e-6 h=1,2 arm=LSx shift=1e-3
x2	mkdir -p out && python film2.py out/x2.jsonl g=0.001,1e-4,1e-5,1e-6 h=1,2 arm=LSx shift=0.01
pl	mkdir -p out && python film2.py out/pl.jsonl g=0.3,0.1,0.03,0.01,0.001,1e-4,1e-6 h=1,2 arm=LS place=1
c9	mkdir -p out && python film2.py out/c9.jsonl g=1e-9 h=1 arm=LS,IF place=0,1
