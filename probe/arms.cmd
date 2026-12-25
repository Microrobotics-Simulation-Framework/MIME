box_a	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm plain wk=td sing=1,rho=1 sing=2,rho=1 sing=2,rho=2 sing=2,rho=0.5 wk=td,sing=2,rho=1 --out out/box_a.jsonl
box_b	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=2 levels=30,r0=1 levels=30,r0=4 levels=30,r0=2,mu=1 --out out/box_b.jsonl
box_c	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=2,sing=2,rho=1 levels=30,r0=2,win=hard wk=td,levels=30,r0=2 levels=30,r0=2,ng=9 sing=2,rho=1,ng=9 --out out/box_c.jsonl
box_16a	mkdir -p out && python run.py --case box --n 16 --arm plain sing=2,rho=1 --out out/box_16a.jsonl
box_16b	mkdir -p out && python run.py --case box --n 16 --arm levels=30,r0=2 levels=30,r0=2,sing=2,rho=1 --out out/box_16b.jsonl
fin_a	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm plain wk=td sing=2,rho=0.2 levels=30,r0=0.2 --out out/fin_a.jsonl
fin_b	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm levels=30,r0=2 levels=30,r0=1 levels=30,r0=2,sing=2,rho=0.2 wk=td,levels=30,r0=2 --out out/fin_b.jsonl
fin_16	mkdir -p out && python run.py --case fin --n 16 --arm plain levels=30,r0=2 levels=30,r0=2,sing=2,rho=0.2 --out out/fin_16.jsonl
near_a	mkdir -p out && python run.py --case near --n 1 2 4 8 --arm plain sing=2,rho=0.25 levels=30,r0=2 levels=30,r0=2,sing=2,rho=0.25 --out out/near_a.jsonl
near_16	mkdir -p out && python run.py --case near --n 16 --arm plain levels=30,r0=2 levels=30,r0=2,sing=2,rho=0.25 --out out/near_16.jsonl
disc_a	mkdir -p out && python run.py --case disc --n 1 2 4 8 16 --arm plain --out out/disc_a.jsonl
t2	python t2.py
