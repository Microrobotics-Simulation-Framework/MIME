r9edg-4-t1	mkdir -p out && for n in psq@0.7853981634 psq ptri pchev pfin; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-4-t2	mkdir -p out && export TIP=1 && for n in psq@0.7853981634 psq; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-4-t3	mkdir -p out && export TIP=1 && for n in ptri pchev; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9edg-4-s1	mkdir -p out && for n in 0 1; do python sweep.py slide ptri .01 $n 20 .013 > out/s_tri_$n.txt; done && python sweep.py refslide ptri .01 20 .013 > out/s_tri_r.txt
r9edg-4-s2	mkdir -p out && for n in 0 1; do python sweep.py slide psq@0.7853981634 .01 $n 20 .013 > out/s_psq_$n.txt; done
r9edg-4-s3	mkdir -p out && python sweep.py slide psq@0.7853981634 .01 1 40 .001 .03 > out/f_psq_1.txt && python sweep.py slide d0.05 .001 1 40 .001 .03 > out/f_d0.05_1.txt
r9edg-4-s4	mkdir -p out && for n in 0 1; do python sweep.py slide pchev .01 $n 5 .0013 > out/s_chev_$n.txt; done
r9edg-4-g1	mkdir -p out && for z in "psq@0.7853981634 .01 1" "d0.05 .001 1"; do python sweep.py grad $z; done > out/g.txt
