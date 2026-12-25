film0	mkdir -p out && python -B film.py 0-30 out/film0.jsonl none,bnw2v
film1	mkdir -p out && python -B film.py 30-60 out/film1.jsonl none,bnw2v
wall0	mkdir -p out && python -B wall.py 0-24 out/wall0.jsonl none/s,none,bnw2v,bnw2v/s
ev0	mkdir -p out && python -B ev.py 770 square 0.6 out/ev0.json none,bnw2v,none/s,bnw2v/s
ev1	mkdir -p out && python -B ev.py 771 tri 0.6 out/ev1.json none,bnw2v,none/s,bnw2v/s
ev2	mkdir -p out && python -B ev.py 772 plate 0.6 out/ev2.json none,bnw2v,none/s,bnw2v/s
ev3	mkdir -p out && python -B ev.py 773 wedge 0.6 out/ev3.json none,bnw2v,none/s,bnw2v/s
ev4	mkdir -p out && python -B ev.py 774 pair 0.6 out/ev4.json none,bnw2v,none/s,bnw2v/s
ev5	mkdir -p out && python -B ev.py 775 wall 0.4 out/ev5.json none,bnw2v,none/s,bnw2v/s
ev6	mkdir -p out && python -B ev.py 776 square 0.6 out/ev6.json none,bnw2v,none/s,bnw2v/s
ev7	mkdir -p out && python -B ev.py 777 tri 0.6 out/ev7.json none,bnw2v,none/s,bnw2v/s
ev8	mkdir -p out && python -B ev.py 778 plate 0.6 out/ev8.json none,bnw2v,none/s,bnw2v/s
ev9	mkdir -p out && python -B ev.py 779 wedge 0.6 out/ev9.json none,bnw2v,none/s,bnw2v/s
ev10	mkdir -p out && python -B ev.py 780 pair 0.6 out/ev10.json none,bnw2v,none/s,bnw2v/s
ev11	mkdir -p out && python -B ev.py 781 wall 0.4 out/ev11.json none,bnw2v,none/s,bnw2v/s
al0	mkdir -p out && for s in 10 11 12; do python -B align.py 0 none,bnw2v $s; done | tee out/al0.txt
al1	mkdir -p out && for s in 13 14 15; do python -B align.py 0 none,bnw2v $s; done | tee out/al1.txt
alh0	mkdir -p out && for s in 30 31 32; do python -B alh.py $s out/alh$s.json; done
alh1	mkdir -p out && for s in 33 34 35; do python -B alh.py $s out/alh$s.json; done
alh2	mkdir -p out && for s in 36 37 38; do python -B alh.py $s out/alh$s.json; done
alh3	mkdir -p out && for s in 39 40 41; do python -B alh.py $s out/alh$s.json; done
motf28	mkdir -p out && python -B mot2.py 28 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf28.jsonl
motf29	mkdir -p out && python -B mot2.py 29 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf29.jsonl
motf30	mkdir -p out && python -B mot2.py 30 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf30.jsonl
motf31	mkdir -p out && python -B mot2.py 31 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf31.jsonl
motf32	mkdir -p out && python -B mot2.py 32 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf32.jsonl
motf33	mkdir -p out && python -B mot2.py 33 flat 0-1 none,bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motf33.jsonl
mots943	mkdir -p out && python -B mot2.py 943 square 0-5 bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzs943.jsonl
mots960	mkdir -p out && python -B mot2.py 960 square 0-5 bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzs960.jsonl
mott955	mkdir -p out && python -B mot2.py 955 tri 0-5 bnw2v 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/motzt955.jsonl
thr0	mkdir -p out && python -B thr/face.py out/g10.jsonl fr:0,fr:6,fr:12,fr:18,fr:24,fr:30,fr:36,dd:vertex,fr:1,fr:7,fr:13 0.3,1e-2,1e-6,1e-12 bnw2v
thr1	mkdir -p out && python -B thr/face.py out/g11.jsonl fr:2,fr:8,fr:14,fr:20,fr:26,fr:32,fr:38,tt:face,fr:3,fr:9,fr:15,dw:hang,plate:face 0.3,1e-2,1e-6,1e-12 bnw2v
accd	mkdir -p out && python -B acc.py drag 40 24 none,bnw2v out/accd.json
accg	mkdir -p out && python -B acc.py gon 40 14 none,bnw2v out/accg.json
