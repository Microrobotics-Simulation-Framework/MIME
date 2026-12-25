r11p1	mkdir -p out && python cost.py out/r11p1.jsonl r11 q=11.3,b=1 q=8,b=1 q=5.657,b=1 q=4,b=1
r11p2	mkdir -p out && python cost.py out/r11p2.jsonl r11 q=2.828,b=1
r11p3	mkdir -p out && python cost.py out/r11p3.jsonl r11 q=2.4,b=1
r11d1	mkdir -p out && python cost.py out/r11d1.jsonl r11 q=11.3,b=1.41 q=5.657,b=.707 q=4,b=.5
r11d2	mkdir -p out && python cost.py out/r11d2.jsonl r11 q=2.828,b=.354
r11h1	mkdir -p out && python cost.py out/r11h1.jsonl r11 q=8,b=8 q=5.657,b=8 q=4,b=8 rho=.8,gamma=.5,kappa=2,b=8 rho=1.6,gamma=.25,kappa=1,b=8 q=5.657,b=8,film=0
r11h2	mkdir -p out && python cost.py out/r11h2.jsonl r11 q=2.828,b=8 rho=1.6,gamma=1,kappa=4,b=8
r11v	mkdir -p out && python cost.py out/r11v.jsonl r11 blind=1,q=16,b=1,drv=.5,tmax=3300
r11w	mkdir -p out && python cost.py out/r11w.jsonl r11 q=16,b=1,drv=.5,tmax=3300
r21p1	mkdir -p out && python cost.py out/r21p1.jsonl r21 q=8,b=1 q=5.657,b=1 q=4,b=1
r21p2	mkdir -p out && python cost.py out/r21p2.jsonl r21 q=2.828,b=1
r21h	mkdir -p out && python cost.py out/r21h.jsonl r21 q=8,b=8 q=5.657,b=8 q=4,b=8 q=4,b=.5
r21v	mkdir -p out && python cost.py out/r21v.jsonl r21 blind=1,q=16,b=1,drv=.5,tmax=3300
r13p1	mkdir -p out && python cost.py out/r13p1.jsonl r13 q=8,b=1 q=5.657,b=1
r13p2	mkdir -p out && python cost.py out/r13p2.jsonl r13 q=4,b=1
r13h	mkdir -p out && python cost.py out/r13h.jsonl r13 q=8,b=8 q=5.657,b=8
r13h2	mkdir -p out && python cost.py out/r13h2.jsonl r13 q=4,b=8
r13d	mkdir -p out && python cost.py out/r13d.jsonl r13 q=11.3,b=1.41 q=5.657,b=.707
r13v	mkdir -p out && python cost.py out/r13v.jsonl r13 blind=1,q=16,b=1,drv=.5,tmax=3300
r23p1	mkdir -p out && python cost.py out/r23p1.jsonl r23 q=8,b=1 q=5.657,b=1 q=5.657,b=8
r23v	mkdir -p out && python cost.py out/r23v.jsonl r23 blind=1,q=16,b=1,drv=.5,tmax=3300
r16p1	mkdir -p out && python cost.py out/r16p1.jsonl r16 q=8,b=1
r16p2	mkdir -p out && python cost.py out/r16p2.jsonl r16 q=5.657,b=8
r16v	mkdir -p out && python cost.py out/r16v.jsonl r16 blind=1,q=16,b=1,drv=.5,tmax=3300
p1f1	mkdir -p out && python cost.py out/p1f1.jsonl p1 q=16,b=1 q=16,b=1,face=4 q=8,b=1,face=4 q=16,b=1,face=1000
p1v	mkdir -p out && python cost.py out/p1v.jsonl p1 blind=1,q=16,b=1,drv=.5,tmax=3300
p2f1	mkdir -p out && python cost.py out/p2f1.jsonl p2 q=16,b=1 q=16,b=1,face=4 q=8,b=1,face=4 q=16,b=1,face=1000
p2v	mkdir -p out && python cost.py out/p2v.jsonl p2 blind=1,q=16,b=1,drv=.5,tmax=3300
p1f2	mkdir -p out && python cost.py out/p1f2.jsonl p1 q=8,b=1
p1f3	mkdir -p out && python cost.py out/p1f3.jsonl p1 q=8,b=1,face=8 q=8,b=1,face=8,edge=.5 q=8,b=1,face=1000
p1f4	mkdir -p out && python cost.py out/p1f4.jsonl p1 q=5.657,b=1,face=4
p1f5	mkdir -p out && python cost.py out/p1f5.jsonl p1 q=4,b=1,face=8 q=4,b=8,face=8
p1f6	mkdir -p out && python cost.py out/p1f6.jsonl p1 q=11.3,b=8,face=2 q=16,b=8 q=16,b=8,face=4
p2f2	mkdir -p out && python cost.py out/p2f2.jsonl p2 q=5.657,b=1,face=4
f31p	mkdir -p out && python cost.py out/f31p.jsonl f31 q=8,b=1 q=5.657,b=1 q=5.657,b=8 q=4,b=1
f31v	mkdir -p out && python cost.py out/f31v.jsonl f31 blind=1,q=16,b=1,drv=.5,tmax=3300
f42p	mkdir -p out && python cost.py out/f42p.jsonl f42 q=8,b=1 q=5.657,b=1 q=5.657,b=8 q=4,b=8
f42v	mkdir -p out && python cost.py out/f42v.jsonl f42 blind=1,q=16,b=1,drv=.5,tmax=3300
