k0	mkdir -p out && python runset.py 50 d3.py p059+--cause
k1	mkdir -p out && python runset.py 50 d3.py p114+--cause
k2	mkdir -p out && python runset.py 50 d3.py p195+--cause
k3	mkdir -p out && python runset.py 50 d3.py p316+--cause
k4	mkdir -p out && python runset.py 50 d3.py p302+--only+graph,tcg,weak:5,chase:8+--tag+rest
k5	mkdir -p out && python runset.py 50 d3.py p302+--only+kcut,strong:5,rank:2:8+--tag+restb p302+--fast+--tag+half+--h+0.625
k6	mkdir -p out && python runset.py 50 d3.py p019+--only+chase:8,kcut,strong:5,rank:2:8+--tag+rest
k7	mkdir -p out && python runset.py 50 d3.py p288_thick p219+--fast+--tag+half+--h+0.625 p219+--fast+--tag+wide+--m+6 p409+--fast+--tag+half+--h+0.5
k8	mkdir -p out && python runset.py 50 d3.py p252+--fast+--tag+half+--h+0.625 p252+--fast+--tag+wide+--m+6 p409+--fast+--tag+wide+--m+6 p412+--fast+--tag+half+--h+0.5
k9	mkdir -p out && python runset.py 50 d3.py p326+--fast+--tag+half+--h+0.625 p326+--fast+--tag+wide+--m+6 p340+--fast+--tag+half+--h+0.5
k10	mkdir -p out && python runset.py 50 d3.py p328+--fast+--tag+half+--h+0.5 p364+--fast+--tag+wide+--m+6 p364+--fast+--tag+half+--h+0.625
k14	mkdir -p out && python runset.py 40 ref3.py p018_thick+6:3 p034_thick+6:3 p246_thick+6:3 p265_thick+6:3 p018_thick+8:3 p034_thick+8:3 p246_thick+8:3
k15	mkdir -p out && python runset.py 50 ref3.py p022+rep+10:3 p334+rep+10:3 p346+rep+10:3
k16	mkdir -p out && python runset.py 50 ref3.py p088+rep+10:3 p347+rep+10:3 p326+rep+10:3
