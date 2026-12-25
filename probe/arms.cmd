fin_m	mkdir -p out && python run.py --case fin --n 1 2 4 --arm levels=5,r0=2,mu=0.5,ng=10 levels=3,r0=2,mu=0.5,ng=10 --out out/fin_m.jsonl
fin_t	mkdir -p out && python run.py --case fin --n 1 2 4 --arm wk=td,levels=5,r0=2,mu=0.5,ng=10 --out out/fin_t.jsonl
