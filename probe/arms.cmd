r9vf2-1-p1	mkdir -p out && python pair.py 128 0 half E 0,1000,3000,10000
r9vf2-1-p2	mkdir -p out && python pair.py 256 0 half E 0,1000,3000
r9vf2-1-p3	mkdir -p out && python pair.py 128 0 same E 0,3000,10000
r9vf2-1-p4	mkdir -p out && python pair.py 128 1 half E 0,1000,3000
r9vf2-1-t1	mkdir -p out && python ch.py 1 .01,.001 0 128 128 E half 0,1000,3000,10000 8
r9vf2-1-t2	mkdir -p out && python ch.py 1 .01,.001 0 128 128 E same 0,1000,3000,10000 8
r9vf2-1-t3	mkdir -p out && python ch.py 1 .01,.001 0 64 64 E half 0,1000,3000,10000 8
r9vf2-1-t4	mkdir -p out && python ch.py 1 .001 0 256 256 E half 0,300,1000,3000 8 && python ch.py 1 .1 0 128 128 E half 0,1000,3000 8 a=0
r9vf2-1-g1	mkdir -p out && python ch.py 1 .01,.001,.0003,.0001 0 128 128 E half 0,30,100,300,1000,3000,10000,30000,100000,300000,1000000 3 a=0
r9vf2-1-g2	mkdir -p out && python ch.py 1 .001,.0003,.0001 0 256 256 E half 0,30,100,300,1000,3000,10000,30000,100000 3 a=0
r9vf2-1-g3	mkdir -p out && python ch.py 1 .0001 0 512 512 E half 0,300,2000,10000 3 a=0 && python ch.py 1 .0001 0 1024 1024 E half 0,2000 1 a=0
r9vf2-1-h1	mkdir -p out && python ch.py 1 .1,.01,.001 1 128 128 E half 0,1000,3000,10000 1 && python ch.py 1 .1,.01,.001 1 256 256 E half 0,1000,3000,10000 1
r9vf2-1-s1	mkdir -p out && python ch.py .05 .01,.001 0 128 64 E half 0,1000,3000 4 && python ch.py .05 .01,.001 0 256 64 E half 0,1000,3000 4
