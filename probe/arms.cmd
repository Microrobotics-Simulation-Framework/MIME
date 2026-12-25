a	mkdir -p out && python dbg2.py flat:4:1e-3:p1:nz2 hc8,htn8 | tee out/a.txt
b	mkdir -p out && python dbg2.py rand:5:1 hc8,ht8 | tee out/b.txt
c	mkdir -p out && python dbg2.py flat:4:1e-3:p0:nz2:L1 hc8,ht8 | tee out/c.txt
