r9spl-1-t1	mkdir -p out && python sweep.py tab pfin .1,.01,.001 0,1 > out/t.txt && python sweep.py tab pfin .1,.01 2 > out/t2.txt
r9spl-1-t2	mkdir -p out && python sweep.py tab ptri .1,.01,.001 0,1 > out/t.txt && python sweep.py tab ptri .01,.001 2 > out/t2.txt
r9spl-1-t3	mkdir -p out && python sweep.py tab psq@0.7853981634 .1,.01,.001 0,1 > out/t.txt && python sweep.py tab psq@0.7853981634 .01,.001 2 > out/t2.txt
r9spl-1-t4	mkdir -p out && python sweep.py tab pchev .1,.01,.001 0,1 > out/t.txt && python sweep.py tab d1 .1,.01,.001 1 > out/t1.txt
r9spl-1-j1	mkdir -p out && CORN=.0002 python sweep.py ref pfin .01,.1 0 1,.7 > out/r.txt && CORN=.00005 python sweep.py ref pfin .001 0 1,.7 > out/r2.txt
r9spl-1-j2	mkdir -p out && CORN=.0002 python sweep.py ref ptri .01,.001 0 1,.7 > out/r.txt && CORN=.00005 python sweep.py ref ptri .001 0 1 > out/r2.txt
r9spl-1-j3	mkdir -p out && CORN=.0002 python sweep.py ref psq@0.7853981634 .01,.001 0 1,.7 > out/r.txt && CORN=.00005 python sweep.py ref psq@0.7853981634 .001 0 1 > out/r2.txt
r9spl-1-q1	mkdir -p out && for q in 7 9; do for n in pfin ptri psq@0.7853981634; do NG=$q python sweep.py tab $n .001 1 > out/q_$q$n.txt; done; done
r9spl-1-s1	mkdir -p out && python sweep.py slide ptri .01 1 20 .013 > out/s.txt
r9spl-1-s2	mkdir -p out && python sweep.py slide ptri .01 1 40 .001 .03 > out/s.txt
r9spl-1-s3	mkdir -p out && python sweep.py slide pfin .01 1 40 .001 .03 > out/s.txt
r9spl-1-s4	mkdir -p out && python sweep.py slide psq@0.7853981634 .01 1 40 .001 .03 > out/s.txt
r9spl-1-g1	mkdir -p out && for n in pfin ptri; do python sweep.py grad $n .01 0; done > out/g.txt
r9spl-1-h1	mkdir -p out && HC=.0003 GR=.5 python sweep.py tab pfin .001 1 > out/t1.txt && HC=.0003 GR=.6 python sweep.py tab pfin .001 1 > out/t2.txt && HC=.0001 GR=.6 python sweep.py tab pfin .001 1 > out/t3.txt
