r9vf2-4-w1	mkdir -p out && python ch.py 1 .1,.01,.001 0 128 128 E half 0,5000 16
r9vf2-4-w2	mkdir -p out && for n in 192 256 320 384 512 768; do python ch.py 1 .0003 0 $n $n E half 0,5000 8 a=0; done
r9vf2-4-w3	mkdir -p out && for n in 384 512 640; do python ch.py 1 .0001 0 $n $n E half 0,5000 8 a=0; done
r9vf2-4-w4	mkdir -p out && for n in 768 1024 1280; do python ch.py 1 .0001 0 $n $n E half 0,5000 4 a=0; done
r9vf2-4-w5	mkdir -p out && for n in 96 128 192 256 320 384; do python ch.py 1 .001 0 $n $n E half 0,5000 8 a=0; done
r9vf2-4-w6	mkdir -p out && python ch.py 1 .1,.01,.001 1 128 128 E half 0,5000,30000 8
r9vf2-4-s1	mkdir -p out && python ch.py .05 .1,.01,.001 0 128 64 E half 0,1000,5000 4
r9vf2-4-s2	mkdir -p out && python ch.py .05 .1,.01,.001 1 128 64 E half 0,1000,5000 4
