r7sc3-a1	python run.py fresh315482-100-b a1.json steps=1 start=soft
r7sc3-a2	python run.py fresh697557-100-b a2.json steps=1 start=soft h=.5
r7sc3-a3	python run.py slant-100-b a3.json steps=1 start=soft h=.5
r7sc3-a4	mkdir -p out && python box3.py out/boxstop-100_A.npz scene=boxstop start=soft rho=100 halt=.4 d=0.06 g=1.25 hm=0.36 dt=0.01 T=.8 out=.025 && python box3.py out/fresh315482-soft-100_A.npz scene=fresh315482 start=soft rho=100 d=0.06 g=1.25 hm=0.36 dt=0.01 T=.8 out=.025
