k_rf	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm sing=2,rho=2,cm=6,bc=1,ng=20 sing=2,rho=2,cm=6,bc=1,ng=12 sing=1,rho=2,cm=6,bc=1,ng=20 --out out/k_rf.jsonl
k_tr	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm wk=tr4,sing=2,rho=2,cm=6,bc=1,ng=20 wk=tr2,sing=2,rho=2,cm=6,bc=1,ng=20 wk=tr8,sing=2,rho=2,cm=6,bc=1,ng=20 --out out/k_tr.jsonl
k_bx	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm sing=2,rho=2,cm=6,bc=1,ng=12 wk=tr4,sing=2,rho=2,cm=6,bc=1,ng=12 --out out/k_bx.jsonl
k_td	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm wk=td,sing=2,rho=2,cm=6,bc=1,ng=20 --out out/k_td.jsonl
