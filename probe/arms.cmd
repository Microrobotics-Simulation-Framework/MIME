r9vf2-2-c1	mkdir -p out && python ch.py 1 .1,.01,.001,.0001 0 128 128 E,V half 0,100,1000,3000,10000,100000 1 cond=1
r9vf2-2-c2	mkdir -p out && python ch.py 1 .01,.001,.0001 0 256 256 E half 0,100,1000,3000,10000,100000 1 cond=1
r9vf2-2-n1	mkdir -p out && python ch.py 1 .1,.01,.001,.0003,.0001 0 128 128 E half 0,100,1000,3000,10000,100000 3 n=8
r9vf2-2-n2	mkdir -p out && python ch.py 1 .1,.01,.001,.0003,.0001 0 128 128 E half 0,100,1000,3000,10000,100000 3 n=5
r9vf2-2-p1	mkdir -p out && TURNS=6 python pair.py 128 0 half E 0,1000,3000,5000,10000 4,7,8
r9vf2-2-p2	mkdir -p out && TURNS=6 python pair.py 256 0 half E 0,100,1000,3000,10000 4,7,8
