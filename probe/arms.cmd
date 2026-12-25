sw_c	mkdir -p out && python run.py --case box --n 2 4 --arm sing=2,rho=2,cm=6,ng=12 --scan 0 2.5 61 --out out/sw_c.jsonl
sw_f	mkdir -p out && python run.py --case box --n 2 --arm sing=2,rho=2,cm=6,ng=12 sing=2,rho=2,cm=6,ng=20 --scan 2.01 2.03 81 --out out/sw_f.jsonl
