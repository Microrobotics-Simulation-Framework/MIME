try	for a in 0.1 0.3 1; do python sol3r.py o$a.json try H0 1 $a; done > log.txt 2>&1 ; cat log.txt
