film0	mkdir -p out && python -B film.py 0-4 out/film0.jsonl none,BW,bn
wall0	mkdir -p out && python -B wall.py 0-6 out/wall0.jsonl none,BW,bn,none/s,BW1/s,bn1/s,BW/s,bn/s
ev0	mkdir -p out && python -B ev.py 701 square 0.25 out/ev0.json none,BW,bn,none/s,bn/s
ev1	mkdir -p out && python -B ev.py 702 wall 0.3 out/ev1.json none,BW,bn,none/s,bn/s
mot0	mkdir -p out && python -B mot2.py 901 square 0-2 none,BW,bn,bn/s 2e-3,1.25e-4,7.8e-6 out/mot0.jsonl
thr0	mkdir -p out && python -B thr/face.py out/thr0.jsonl fr:0,dd:vertex 1e-2,1e-10 bw,bn
acc0	mkdir -p out && python -B t1.py && python -B acc.py drag 2 1 none,BW,bn out/acc0.json
