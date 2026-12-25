t3	python t3.py
bx_l2	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=2,ng=12 --out out/bx_l2.jsonl
bx_l1	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=1,ng=12 levels=30,r0=0.5,ng=12 --out out/bx_l1.jsonl
bx_l4	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=4,ng=12 --out out/bx_l4.jsonl
bx_mu	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=2,mu=1,ng=12 levels=30,r0=2,lmin=3,ng=12 --out out/bx_mu.jsonl
bx_ls	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm levels=30,r0=2,sing=2,rho=2,cm=6,ng=12 --out out/bx_ls.jsonl
bx_s	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm sing=2,rho=2,cm=6,ng=12 sing=2,rho=2,cm=4,ng=12 sing=2,rho=1,cm=6,ng=12 sing=1,rho=2,cm=6,ng=12 plain,ng=12 --out out/bx_s.jsonl
bx_s16	mkdir -p out && python run.py --case box --n 16 --arm sing=2,rho=2,cm=6,ng=8 --out out/bx_s16.jsonl
bx_chk	mkdir -p out && python run.py --case box --n 2 4 --arm levels=30,r0=2,win=hard,ng=12 levels=30,r0=2,ng=12,eps=1e-10 levels=30,r0=2,ng=16 --out out/bx_chk.jsonl
nr_l	mkdir -p out && python run.py --case near --n 1 2 4 8 --arm levels=30,r0=2,ng=12 levels=30,r0=1,ng=12 --out out/nr_l.jsonl
fn_l	mkdir -p out && python run.py --case fin --n 1 2 4 8 --arm levels=30,r0=2,ng=12 levels=30,r0=1,ng=12 --out out/fn_l.jsonl
fn_16	mkdir -p out && python run.py --case fin --n 16 --arm levels=30,r0=1,ng=10 --out out/fn_16.jsonl
