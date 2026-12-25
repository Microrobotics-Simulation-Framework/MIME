sc_plain	mkdir -p out && python run.py --case box --n 2 --arm plain sing=2,rho=1 --scan 0 2.5 61 --out out/sc_plain.jsonl
sc_lev	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,ng=12 --scan 0 2.5 61 --out out/sc_lev.jsonl
sc_hard	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,win=hard,ng=12 --scan 0 2.5 61 --out out/sc_hard.jsonl
sc_fin	mkdir -p out && python run.py --case fin --n 4 --arm levels=30,r0=2,ng=12 --scan 0 2.5 41 --out out/sc_fin.jsonl
fs1_lev	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,ng=12 --scan 0.40 0.42 81 --out out/fs1_lev.jsonl
fs1_hard	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,win=hard,ng=12 --scan 0.40 0.42 81 --out out/fs1_hard.jsonl
fs2_lev	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,ng=12 --scan 1.13 1.15 81 --out out/fs2_lev.jsonl
fs2_hard	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,win=hard,ng=12 --scan 1.13 1.15 81 --out out/fs2_hard.jsonl
fs3_lev	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,ng=12 --scan 2.01 2.03 81 --out out/fs3_lev.jsonl
fs3_hard	mkdir -p out && python run.py --case box --n 2 --arm levels=30,r0=2,win=hard,ng=12 --scan 2.01 2.03 81 --out out/fs3_hard.jsonl
fs1_ps	mkdir -p out && python run.py --case box --n 2 --arm plain sing=2,rho=1 --scan 0.40 0.42 81 --out out/fs1_ps.jsonl
line	mkdir -p out && python run.py --case box --n 2 --arm plain sing=2,rho=1 levels=30,r0=2,ng=12 levels=30,r0=2,win=hard,ng=12 --line 1e-6 --out out/line.jsonl
