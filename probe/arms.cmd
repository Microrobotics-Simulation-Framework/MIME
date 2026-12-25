si1000	python arm.py si1000.jsonl sweep 1000 side=in forms=snap,klin,kc1,kflat beta=10000
sj1000	python arm.py sj1000.jsonl sweep 1000 side=in forms=blklin,blkc1,blkflat beta=10000
so1000	python arm.py so1000.jsonl sweep 1000 side=out forms=snap,klin,kc1,kflat,blkc1 beta=10000
sp1000	python arm.py sp1000.jsonl sweep 1000 side=out forms=flxlin,flxc1,flxflat beta=10000
si100	python arm.py si100.jsonl sweep 100 side=in forms=snap,klin,kc1,kflat beta=10000
sj100	python arm.py sj100.jsonl sweep 100 side=in forms=blklin,blkc1,blkflat beta=10000
so100	python arm.py so100.jsonl sweep 100 side=out forms=snap,klin,kc1,kflat,blkc1 beta=10000
sp100	python arm.py sp100.jsonl sweep 100 side=out forms=flxlin,flxc1,flxflat beta=10000
sb10	python arm.py sb10.jsonl sweep 10 forms=snap,fade,klin,kflat,flxc1,flxflat,still beta=10000
sb1	python arm.py sb1.jsonl sweep 1 forms=snap,fade,klin,kflat,flxc1,flxflat,still beta=10000
sb0p1	python arm.py sb0p1.jsonl sweep 0.1 forms=snap,fade,klin,kflat,flxc1,flxflat,still beta=10000
sx1	python arm.py sx1.jsonl sweep 1000 side=in n=5120 forms=snap,blklin,blkc1 beta=10000
sx2	python arm.py sx2.jsonl sweep 1000 side=in n=5120 forms=klin,kc1,blkflat beta=10000
sx3	python arm.py sx3.jsonl sweep 1000 side=out n=5120 forms=snap,flxlin,flxc1 beta=10000
sx4	python arm.py sx4.jsonl sweep 1000 side=out n=5120 forms=klin,kc1,flxflat beta=10000
sr26	python arm.py sr26.jsonl sweep 1000 Rp=2.6 Nc=12 n=5,20,80,320 forms=snap,kflat,flxc1,flxflat,still beta=10000
sr36	python arm.py sr36.jsonl sweep 1000 Rp=3.6 Nc=14 n=5,20,80,320 forms=snap,kflat,flxc1,flxflat,still beta=10000
sr50	python arm.py sr50.jsonl sweep 1000 Rp=5.0 Nc=18 n=5,20,80,320 forms=snap,kflat,flxc1,flxflat,still beta=10000
sw05	python arm.py sw05.jsonl sweep 1000 W=0.5 forms=kflat,flxc1,flxflat beta=10000
sw2	python arm.py sw2.jsonl sweep 1000 W=2 Nc=14 forms=kflat,flxc1,flxflat beta=10000
sf1000	python arm.py sf1000.jsonl fast 1000 n=5,20,80,320 forms=snap,kflat,flxflat beta=10000
sf10	python arm.py sf10.jsonl fast 10 n=5,20,80,320 forms=snap,kflat,flxflat beta=10000
sf1000x	python arm.py sf1000x.jsonl fast 1000 n=1280 forms=snap,flxflat beta=10000
sc1000	python birth.py sc1000.jsonl 1000 5,20,80,320 10000
sc100	python birth.py sc100.jsonl 100 5,20,80,320 10000
sc1	python birth.py sc1.jsonl 1 5,20,80,320 10000
sc1000x	python birth.py sc1000x.jsonl 1000 1280 10000
