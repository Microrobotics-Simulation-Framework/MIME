r9vgp-1-p1	mkdir -p out && python pair.py 256 0 half
r9vgp-1-p2	mkdir -p out && python pair.py 256 0 same
r9vgp-1-p3	mkdir -p out && python pair.py 512 0 half 0,1,2,3,4,5,6
r9vgp-1-p4	mkdir -p out && python pair.py 512 0 half 7,8,9,10,11,12
r9vgp-1-s1	mkdir -p out && for n in 32 64 128; do python run.py 0.05 .1,.01,.001 0:128,0:256 V cubic press=half cond=1 nB=$n; done
r9vgp-1-s2	mkdir -p out && for n in 32 64 128; do python run.py 0.05 .1,.01,.001 0:512 V cubic press=half cond=1 nB=$n; done
r9vgp-1-s3	mkdir -p out && for n in 64 128; do python run.py 0.05 .001 0:1024 V cubic press=half nB=$n; done; python run.py 0.05 .001,.01 1:256,1:512 V cubic press=half nB=64
r9vgp-1-s4	mkdir -p out && for p in half same; do python phase.py .05 .001 0 512 64 $p 8 1; python phase.py .05 .01 0 256 64 $p 8 1; done
r9vgp-1-d1	mkdir -p out && python run.py 1 .001 0:1024 V cubic press=half; python run.py 1 .001 0:1024 V cubic press=same; python phase.py 1 .001 0 512 512 same 8 1; python phase.py 1 .001 0 1024 1024 half 6 0
