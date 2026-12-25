sh-H0-1	python sol3r.py o.json shake H0 1 0.05 > log.txt 2>&1 ; cat log.txt
sh-H0-1e4	python sol3r.py o.json shake H0 1e4 0.05 > log.txt 2>&1 ; cat log.txt
sh-H0-inf	python sol3r.py o.json shake H0 inf 0.05 > log.txt 2>&1 ; cat log.txt
sp-H0	python sol3r.py o.json spin H0 1,1e4,inf > log.txt 2>&1 ; cat log.txt
sh-H1-1	python sol3r.py o.json shake H1 1 0.05 > log.txt 2>&1 ; cat log.txt
sh-H1-1e4	python sol3r.py o.json shake H1 1e4 0.05 > log.txt 2>&1 ; cat log.txt
sh-H1-inf	python sol3r.py o.json shake H1 inf 0.05 > log.txt 2>&1 ; cat log.txt
sp-H1	python sol3r.py o.json spin H1 1,1e4,inf > log.txt 2>&1 ; cat log.txt
