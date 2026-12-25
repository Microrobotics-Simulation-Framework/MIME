a	mkdir -p out && python dbg2.py flat:4:1e-6:p1:nz2 ht8 | tee out/a.txt
b	mkdir -p out && python dbg2.py flat:4:1e-3:p1:nz2 hc8,htn8 | tee out/b.txt
c	mkdir -p out && python spec4.py out/c.json ht8,hc8/flat:4:1e-6:p1:nz2 ht8,hc8/flat:4:1e-9:p1:nz2 ht8,hc8/flat:4:1e-4:p1:nz2
d	mkdir -p out && python spec4.py out/d.json ht8,hc8/film:6:1e-2:p0
