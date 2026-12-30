r9edg-3-h0	mkdir -p out && export ROOM=-4,4,-4,6 && for t in .34 .7 1.25 2; do for h in .5 1 2; do THICK=$t HR=$h python sweep.py tab d1 .1,.001 1 >> out/h_0.txt; done; done
r9edg-3-h1	mkdir -p out && export ROOM=-4,4,-4,6 && for t in .34 .7 1.25 2; do for h in .5 1 2; do THICK=$t HR=$h python sweep.py tab d0.05 .1,.001 1 >> out/h_1.txt; done; done
r9edg-3-h2	mkdir -p out && export ROOM=-4,4,-4,6 && for t in .34 .7 1.25 2; do for h in .5 1 2; do THICK=$t HR=$h python sweep.py tab psq@0.7853981634 .1,.001 1 >> out/h_2.txt; done; done
r9edg-3-r0	mkdir -p out && export ROOM=-4,4,-4,6 && for n in d1 d0.05 psq@0.7853981634; do python sweep.py ref $n .1,.001 0 1.4,1 > out/r_$n.txt; done
r9edg-3-h3	mkdir -p out && export ROOM=-4,4,-4,6 && for n in d1 d0.05 psq@0.7853981634; do THICK=1.25 HR=2 python sweep.py slide $n .001 1 20 .026 > out/s_$n.txt; done
