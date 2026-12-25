nr_w	mkdir -p out && python run.py --case near --n 1 2 4 8 --arm sing=2,rho=2,cm=6,wc=1,ng=12 sing=2,rho=0.25,cm=6,ng=12 plain,ng=12 --out out/nr_w.jsonl
bx_w	mkdir -p out && python run.py --case box --n 1 2 4 8 --arm sing=2,rho=2,cm=6,wc=1,ng=12 --out out/bx_w.jsonl
nr_16	mkdir -p out && python run.py --case near --n 16 --arm sing=2,rho=2,cm=6,wc=1,ng=8 --out out/nr_16.jsonl
