ge1e5	python arm.py ge1e5.jsonl energy 100000 n=5,20,80,320 forms=snap,klin,kflat,flxflat,flxc1,coef,nodal
ge1000	python arm.py ge1000.jsonl energy 1000 n=5,20,80,320 forms=snap,klin,kflat,flxflat,flxc1,coef,nodal
ge10	python arm.py ge10.jsonl energy 10 n=5,20,80 forms=snap,klin,kflat,flxflat,flxc1,coef,nodal
ge01	python arm.py ge01.jsonl energy 0.1 n=5,20,80 forms=snap,klin,kflat,flxflat,flxc1,coef,nodal
gb1000	python birth.py gb1000.jsonl 1000 5,20,80,320 10000
gb1000x	python birth.py gb1000x.jsonl 1000 1280 10000
gb100	python birth.py gb100.jsonl 100 5,20,80,320 10000
gb1	python birth.py gb1.jsonl 1 5,20,80,320 10000
