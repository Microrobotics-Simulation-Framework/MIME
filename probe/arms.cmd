tf_a	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm wk=tr1,ng=9 wk=tr2,ng=9 wk=tr4,ng=9 wk=tr8,ng=9 --out out/tf_a.jsonl
tb_a	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm wk=tr1,ng=9 wk=tr2,ng=9 wk=tr4,ng=9 wk=tr8,ng=9 --out out/tb_a.jsonl
tb_s	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm wk=tr2,sing=2,rho=2,cm=6,ng=12 wk=tr4,sing=2,rho=2,cm=6,ng=12 --out out/tb_s.jsonl
tf_s	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm wk=tr2,levels=30,r0=1,wm=6,ng=14 wk=tr4,ng=14 --out out/tf_s.jsonl
