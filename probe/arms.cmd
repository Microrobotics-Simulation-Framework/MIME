q_f	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm wk=rq,ng=9 wk=rqq,ng=9 wk=rq,sing=2,rho=2,cm=6,bc=1,ng=12 --out out/q_f.jsonl
q_b	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm wk=rq,ng=9 wk=rqq,ng=9 wk=rqq,sing=2,rho=2,cm=6,ng=12 --out out/q_b.jsonl
q_l	mkdir -p out && python run.py --case fin --n 1 2 4 --arm wk=rq,levels=30,r0=1,wm=6,ng=14 wk=rqq,levels=30,r0=1,wm=6,ng=14 --out out/q_l.jsonl
