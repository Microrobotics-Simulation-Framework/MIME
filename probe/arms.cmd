r9edg-1-t1	mkdir -p out && python sweep.py tab d0.05 .1,.01,.001,.0001 0,1,2 > out/t1.txt && python sweep.py tab d0.2 .1,.01,.001,.0001 0,1,2 > out/t2.txt
r9edg-1-t2	mkdir -p out && python sweep.py tab d1 .1,.01,.001,.0001 0,1,2 > out/t3.txt
r9edg-1-t3	mkdir -p out && python sweep.py tab b0.5x0.5@0.7853981634 .1,.01,.001,.0001 0,1,2 > out/t4.txt
r9edg-1-t4	mkdir -p out && python sweep.py tab b0.5x0.5@0.485 .1,.01,.001 0,1,2 > out/t5.txt && python sweep.py tab b0.5x0.5@0 .1,.01,.001 0,1,2 > out/t6.txt
r9edg-1-t5	mkdir -p out && python sweep.py tab b1x0.025@1.5707963268 .1,.01,.001 0,1,2 > out/t7.txt && python sweep.py tab b1x0.025@1.2 .1,.01,.001 0,1,2 > out/t8.txt
r9edg-1-r1	mkdir -p out && for n in d0.05 d0.2 d1; do python sweep.py ref $n .1,.01,.001,.0001 0 1.4,1 > out/r_$n.txt; done
r9edg-1-r2	mkdir -p out && for n in b0.5x0.5@0.7853981634 b0.5x0.5@0.485 b0.5x0.5@0; do python sweep.py ref $n .1,.01,.001,.0001 0 1.4,1 > out/r_$n.txt; done
r9edg-1-r3	mkdir -p out && for n in b1x0.025@1.5707963268 b1x0.025@1.2; do python sweep.py ref $n .1,.01,.001 0 1.4,1 > out/r_$n.txt; done
r9edg-1-s1	mkdir -p out && python sweep.py slide d0.05 .001 0 20 .013 > out/s_d0.05_0.txt && python sweep.py slide d0.05 .001 1 20 .013 > out/s_d0.05_1.txt && python sweep.py refslide d0.05 .001 20 .013 > out/s_d0.05_r.txt
r9edg-1-s2	mkdir -p out && python sweep.py slide b0.5x0.5@0.7853981634 .01 0 20 .013 > out/s_sq_0.txt && python sweep.py slide b0.5x0.5@0.7853981634 .01 1 20 .013 > out/s_sq_1.txt && python sweep.py refslide b0.5x0.5@0.7853981634 .01 20 .013 > out/s_sq_r.txt
r9edg-1-s3	mkdir -p out && python sweep.py slide b1x0.025@1.5707963268 .01 0 20 .013 > out/s_strip_0.txt && python sweep.py slide b1x0.025@1.5707963268 .01 1 20 .013 > out/s_strip_1.txt && python sweep.py refslide b1x0.025@1.5707963268 .01 20 .013 > out/s_strip_r.txt
r9edg-1-s4	mkdir -p out && python sweep.py slide d1 .001 0 20 .013 > out/s_d1_0.txt && python sweep.py slide d1 .001 1 20 .013 > out/s_d1_1.txt && python sweep.py refslide d1 .001 20 .013 > out/s_d1_r.txt
r9edg-1-f1	mkdir -p out && python sweep.py slide d0.05 .001 0 40 .001 .03 > out/f_d0.05_0.txt && python sweep.py slide d0.05 .001 1 40 .001 .03 > out/f_d0.05_1.txt && python sweep.py slide b0.5x0.5@0.7853981634 .01 0 40 .001 .03 > out/f_sq_0.txt && python sweep.py slide b0.5x0.5@0.7853981634 .01 1 40 .001 .03 > out/f_sq_1.txt
r9edg-1-g1	mkdir -p out && for z in "d0.05 .001" "b0.5x0.5@0.7853981634 .01" "d1 .001" "b1x0.025@1.5707963268 .01"; do python sweep.py grad $z 0; python sweep.py grad $z 1; done > out/g.txt
r9edg-1-c1	mkdir -p out && for z in "d0.05 .001 0" "d0.05 .001 1" "d1 .001 0" "b0.5x0.5@0.7853981634 .01 0" "b0.5x0.5@0.7853981634 .01 1" "b0.5x0.5@0 .001 0" "b1x0.025@1.2 .001 0"; do python sweep.py arms $z; done > out/c.txt
