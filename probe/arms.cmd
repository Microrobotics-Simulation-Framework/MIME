fo1000	python arm.py fo1000.jsonl sweep 1000 side=out forms=flxlin,flxc1,flxflat
fo1000x	python arm.py fo1000x.jsonl sweep 1000 side=out n=5120 forms=flxlin,flxc1,flxflat
fo100	python arm.py fo100.jsonl sweep 100 side=out forms=flxlin,flxc1,flxflat
fb1000	python arm.py fb1000.jsonl sweep 1000 forms=flxlin,flxc1,flxflat
fb1000r	python arm.py fb1000r.jsonl sweep 1000 Rp=3.6 Nc=14 forms=flxc1,flxflat
fb1	python arm.py fb1.jsonl sweep 1 forms=flxlin,flxc1,flxflat
fe1000	python arm.py fe1000.jsonl energy 1000 n=5,20,80,320 forms=flxlin,flxc1,flxflat
fe1e5	python arm.py fe1e5.jsonl energy 100000 n=5,20,80,320 forms=flxlin,flxc1,flxflat
ff1000	python arm.py ff1000.jsonl fast 1000 n=20,80,320,1280 forms=snap,flxc1,flxflat
