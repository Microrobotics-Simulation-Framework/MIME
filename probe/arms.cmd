film0	mkdir -p out && python -B film.py 0-15 out/film0.jsonl none,bnw,bnw2
film1	mkdir -p out && python -B film.py 15-30 out/film1.jsonl none,bnw,bnw2
film2	mkdir -p out && python -B film.py 30-45 out/film2.jsonl none,bnw,bnw2
film3	mkdir -p out && python -B film.py 45-60 out/film3.jsonl none,bnw,bnw2
wall0	mkdir -p out && python -B wall.py 0-24 out/wall0.jsonl none/s,none,bnw2/s,bnw/s
ev0	mkdir -p out && python -B ev.py 750 square 0.6 out/ev0.json none,bnw,bnw2,none/s,bnw2/s
ev1	mkdir -p out && python -B ev.py 751 tri 0.6 out/ev1.json none,bnw,bnw2,none/s,bnw2/s
ev2	mkdir -p out && python -B ev.py 752 plate 0.6 out/ev2.json none,bnw,bnw2,none/s,bnw2/s
ev3	mkdir -p out && python -B ev.py 753 wedge 0.6 out/ev3.json none,bnw,bnw2,none/s,bnw2/s
ev4	mkdir -p out && python -B ev.py 754 pair 0.6 out/ev4.json none,bnw,bnw2,none/s,bnw2/s
ev5	mkdir -p out && python -B ev.py 755 wall 0.4 out/ev5.json none,bnw,bnw2,none/s,bnw2/s
ev6	mkdir -p out && python -B ev.py 756 square 0.6 out/ev6.json none,bnw,bnw2,none/s,bnw2/s
ev7	mkdir -p out && python -B ev.py 757 tri 0.6 out/ev7.json none,bnw,bnw2,none/s,bnw2/s
ev8	mkdir -p out && python -B ev.py 758 plate 0.6 out/ev8.json none,bnw,bnw2,none/s,bnw2/s
ev9	mkdir -p out && python -B ev.py 759 wedge 0.6 out/ev9.json none,bnw,bnw2,none/s,bnw2/s
ev10	mkdir -p out && python -B ev.py 760 pair 0.6 out/ev10.json none,bnw,bnw2,none/s,bnw2/s
ev11	mkdir -p out && python -B ev.py 761 wall 0.4 out/ev11.json none,bnw,bnw2,none/s,bnw2/s
al0	mkdir -p out && for s in 10 11 12; do python -B align.py 0 none,BW,bnp,bnw,bnw2 $s; done | tee out/al0.txt
al1	mkdir -p out && for s in 13 14 15; do python -B align.py 0 none,BW,bnp,bnw,bnw2 $s; done | tee out/al1.txt
al2	mkdir -p out && for s in 16 17 18; do python -B align.py 0 none,BW,bnp,bnw,bnw2 $s; done | tee out/al2.txt
al3	mkdir -p out && for s in 19 20 21; do python -B align.py 0 none,BW,bnp,bnw,bnw2 $s; done | tee out/al3.txt
motf20	mkdir -p out && python -B mot2.py 20 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf20.jsonl
motf21	mkdir -p out && python -B mot2.py 21 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf21.jsonl
motf22	mkdir -p out && python -B mot2.py 22 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf22.jsonl
motf23	mkdir -p out && python -B mot2.py 23 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf23.jsonl
motf24	mkdir -p out && python -B mot2.py 24 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf24.jsonl
motf25	mkdir -p out && python -B mot2.py 25 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf25.jsonl
motf26	mkdir -p out && python -B mot2.py 26 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf26.jsonl
motf27	mkdir -p out && python -B mot2.py 27 flat 0-1 none,BW,bnp,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf27.jsonl
mots943	mkdir -p out && python -B mot2.py 943 square 0-4 none,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzs943.jsonl
mots960	mkdir -p out && python -B mot2.py 960 square 0-4 none,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzs960.jsonl
mott955	mkdir -p out && python -B mot2.py 955 tri 0-4 none,bnw,bnw2 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzt955.jsonl
thr0	mkdir -p out && python -B thr/face.py out/g10.jsonl fr:0,fr:6,fr:12,fr:18,fr:24,fr:30,fr:36,dd:vertex,fr:1,fr:7,fr:13 0.3,1e-2,1e-6,1e-12 bnw,bnw2
thr1	mkdir -p out && python -B thr/face.py out/g11.jsonl fr:2,fr:8,fr:14,fr:20,fr:26,fr:32,fr:38,tt:face,fr:3,fr:9,fr:15,dw:hang,plate:face 0.3,1e-2,1e-6,1e-12 bnw,bnw2
accd	mkdir -p out && python -B acc.py drag 40 24 none,bnw,bnw2 out/accd.json
accg	mkdir -p out && python -B acc.py gon 40 14 none,bnw,bnw2 out/accg.json
