filmr0	mkdir -p out && python -B film.py 0-3 out/filmr0.jsonl none,BW,bn,bnp 1,0.5,0.25,0.125
filmr1	mkdir -p out && python -B film.py 5-8 out/filmr1.jsonl none,BW,bn,bnp 1,0.5,0.25,0.125
filmr2	mkdir -p out && python -B film.py 20-23 out/filmr2.jsonl none,BW,bn,bnp 1,0.5,0.25,0.125
filmr3	mkdir -p out && python -B film.py 25-28 out/filmr3.jsonl none,BW,bn,bnp 1,0.5,0.25,0.125
mot0	mkdir -p out && python -B mot2.py 920 square 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot0.jsonl
mot1	mkdir -p out && python -B mot2.py 921 tri 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot1.jsonl
mot2	mkdir -p out && python -B mot2.py 922 plate 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot2.jsonl
mot3	mkdir -p out && python -B mot2.py 923 wedge 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot3.jsonl
mot4	mkdir -p out && python -B mot2.py 924 square 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot4.jsonl
mot5	mkdir -p out && python -B mot2.py 925 tri 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot5.jsonl
mot6	mkdir -p out && python -B mot2.py 926 plate 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot6.jsonl
mot7	mkdir -p out && python -B mot2.py 927 wedge 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot7.jsonl
mot8	mkdir -p out && python -B mot2.py 928 square 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot8.jsonl
mot9	mkdir -p out && python -B mot2.py 929 tri 0-4 none,BW,bn,bnp,bnp/s 5e-4,1.25e-4,3.125e-5,7.8125e-6,1.953125e-6 out/mot9.jsonl
kick0a	mkdir -p out && python -B mot2.py 920 square 0-4 none,BW,bnp 1.25e-4 out/kick0a.jsonl 0.5
kick0b	mkdir -p out && python -B mot2.py 920 square 0-4 none,bnp 3.125e-5 out/kick0b.jsonl 0.25
kick1a	mkdir -p out && python -B mot2.py 921 tri 0-4 none,BW,bnp 1.25e-4 out/kick1a.jsonl 0.5
kick1b	mkdir -p out && python -B mot2.py 921 tri 0-4 none,bnp 3.125e-5 out/kick1b.jsonl 0.25
kick2a	mkdir -p out && python -B mot2.py 922 plate 0-4 none,BW,bnp 1.25e-4 out/kick2a.jsonl 0.5
kick2b	mkdir -p out && python -B mot2.py 922 plate 0-4 none,bnp 3.125e-5 out/kick2b.jsonl 0.25
thr0	mkdir -p out && python -B thr/face.py out/g0.jsonl fr:0,fr:6,fr:12,fr:18,fr:24,fr:30,fr:36,dd:vertex 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
thr1	mkdir -p out && python -B thr/face.py out/g1.jsonl fr:1,fr:7,fr:13,fr:19,fr:25,fr:31,fr:37,two:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
thr2	mkdir -p out && python -B thr/face.py out/g2.jsonl fr:2,fr:8,fr:14,fr:20,fr:26,fr:32,fr:38,tt:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
thr3	mkdir -p out && python -B thr/face.py out/g3.jsonl fr:3,fr:9,fr:15,fr:21,fr:27,fr:33,fr:39,dw:hang 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
thr4	mkdir -p out && python -B thr/face.py out/g4.jsonl fr:4,fr:10,fr:16,fr:22,fr:28,fr:34,dd:face,plate:face 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
thr5	mkdir -p out && python -B thr/face.py out/g5.jsonl fr:5,fr:11,fr:17,fr:23,fr:29,fr:35,dd:end,plate:hang 0.3,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12 bw,bnp
accd	mkdir -p out && python -B acc.py drag 40 24 none,BW,bn,bnp out/accd.json
accg	mkdir -p out && python -B acc.py gon 40 14 none,BW,bn,bnp out/accg.json
acce	mkdir -p out && python -B acc.py exact 40 20 none,BW,bn,bnp out/acce.json
