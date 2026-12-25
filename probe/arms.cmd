h_0	mkdir -p out && python run.py --case fin --n 2 --arm levels=4,seg=0.3,ng=9 levels=4,seg=0.3,sext=0.75,ng=9 --out out/h_0.jsonl
h_1	mkdir -p out && python run.py --case fin --n 2 --arm levels=4,seg=0.3,sext=1.5,ng=9 levels=4,seg=0.3,sext=3.0,ng=9 --out out/h_1.jsonl
h_2	mkdir -p out && python run.py --case fin --n 4 --arm levels=3,seg=0.3,ng=9 levels=3,seg=0.3,sext=3.0,ng=9 --out out/h_2.jsonl
