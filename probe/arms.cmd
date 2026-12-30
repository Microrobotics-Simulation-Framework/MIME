r9edg-2-t1	mkdir -p out && for n in d0.05 d0.2 d1 d0.05r0.7; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-2-t2	mkdir -p out && for n in b0.5x0.5@0.7853981634 b0.5x0.5@0.485 b0.5x0.5@0; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-2-t3	mkdir -p out && for n in b1x0.025@1.5707963268 b1x0.025@1.2; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-2-t4	mkdir -p out && for n in psq@0.7853981634 psq ptri pfin pchev; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-2-t5	mkdir -p out && for n in d0.05 d1; do python sweep.py tab $n .01,.001 2 > out/t2_$n.txt; done && for n in b0.5x0.5@0.7853981634 psq@0.7853981634 pchev; do python sweep.py tab $n .01 2 > out/t2_$n.txt; done
r9edg-2-r1	mkdir -p out && for n in d0.05r0.7 b1x0.025@1.5707963268 pfin; do python sweep.py ref $n .1,.01,.001 0 1.4,1 > out/r_$n.txt; done
r9edg-2-r2	mkdir -p out && for n in psq@0.7853981634 psq ptri pchev; do python sweep.py ref $n .1,.01,.001 0 1.4,1 > out/r_$n.txt; done
r9edg-2-s1	mkdir -p out && for n in 0 1; do python sweep.py slide d0.05 .001 $n 20 .013 > out/s_d0.05_$n.txt; done && python sweep.py refslide d0.05 .001 20 .013 > out/s_d0.05_r.txt
r9edg-2-s3	mkdir -p out && for n in 0 1; do python sweep.py slide b1x0.025@1.5707963268 .01 $n 20 .013 > out/s_strip_$n.txt; done && python sweep.py refslide b1x0.025@1.5707963268 .01 20 .013 > out/s_strip_r.txt
r9edg-2-s4	mkdir -p out && for n in 0 1; do python sweep.py slide d1 .001 $n 20 .013 > out/s_d1_$n.txt; done && python sweep.py refslide d1 .001 20 .013 > out/s_d1_r.txt
r9edg-2-s5	mkdir -p out && for n in 0 1; do python sweep.py slide psq@0.7853981634 .01 $n 20 .013 > out/s_psq_$n.txt; done && python sweep.py refslide psq@0.7853981634 .01 20 .013 > out/s_psq_r.txt
r9edg-2-s6	mkdir -p out && for n in 0 1; do python sweep.py slide pchev .01 $n 5 .0013 > out/s_chev_$n.txt; done && python sweep.py refslide pchev .01 5 .0013 > out/s_chev_r.txt
r9edg-2-c1	mkdir -p out && for z in "pchev .01 0" "pchev .01 1" "psq@0.7853981634 .01 1"; do python sweep.py arms $z; done > out/c.txt
r9edg-2-g1	mkdir -p out && for z in "pchev .01 1" "psq@0.7853981634 .01 1"; do python sweep.py grad $z; done > out/g.txt
