ln_w	mkdir -p out && python run.py --case box --n 1 --arm levels=30,r0=2,wm=6,ng=16 levels=30,r0=2,wm=6,ng=22 levels=30,r0=2,wm=9,ng=22 levels=30,r0=2,wm=3,ng=16 --line 1e-6 --out out/ln_w.jsonl
bx_wm	mkdir -p out && python run.py --case box --n 1 2 --arm levels=30,r0=2,wm=6,ng=16 levels=30,r0=1,wm=6,ng=16 --out out/bx_wm.jsonl
ln_h	mkdir -p out && python run.py --case box --n 1 --arm levels=30,r0=2,win=hard,ng=12 plain,ng=12 --line 1e-6 --out out/ln_h.jsonl
