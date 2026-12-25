ln_s	mkdir -p out && python run.py --case box --n 2 --arm sing=2,rho=2,cm=6,ng=6 sing=2,rho=2,cm=6,ng=12 sing=2,rho=2,cm=6,ng=20 sing=2,rho=2,cm=6,ng=30 --line 1e-6 --out out/ln_s.jsonl
ln_l	mkdir -p out && python run.py --case box --n 1 --arm levels=30,r0=2,ng=8 levels=30,r0=2,ng=12 levels=30,r0=2,ng=16 levels=30,r0=2,ng=22 --line 1e-6 --out out/ln_l.jsonl
