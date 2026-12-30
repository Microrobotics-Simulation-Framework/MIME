r9spl-3-n1	mkdir -p out && for n in p40 p40@.4 psq@0.485; do CORN=.0002 python sweep.py ref $n .003 .07 1,.7 > out/r_$n.txt; done
r9spl-3-n2	mkdir -p out && for n in p40 p40@.4 psq@0.485; do python sweep.py at $n .003 .07 0,1,2 > out/n_$n.txt; done
r9spl-3-t1	mkdir -p out && for n in pfin ptri; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done
r9spl-3-t2	mkdir -p out && for n in psq@0.7853981634 pchev; do python sweep.py tab $n .1,.01,.001 0,1 > out/t_$n.txt; done && for t in 0 1e-8 1e-4; do TAU=$t python sweep.py tab ptri .001 1 > out/tau_$t.txt; done
r9spl-3-s1	mkdir -p out && python sweep.py slide ptri .001 1 40 .001 .03 > out/s.txt
r9spl-3-s2	mkdir -p out && python sweep.py slide pfin .001 1 40 .001 .03 > out/s.txt
r9spl-3-s3	mkdir -p out && python sweep.py slide ptri .01 0 40 .001 .03 > out/s.txt && python sweep.py slide pfin .01 0 40 .001 .03 > out/s2.txt
r9spl-3-g1	mkdir -p out && for n in pfin ptri; do python sweep.py grad $n .01 0; done > out/g.txt
