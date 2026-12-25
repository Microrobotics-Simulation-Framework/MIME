in1000	python arm.py in1000.jsonl sweep 1000 side=in forms=snap,klin,kc1,kflat,blklin,blkc1,blkflat
out1000	python arm.py out1000.jsonl sweep 1000 side=out forms=snap,klin,kc1,kflat,blklin,blkc1,blkflat
in100	python arm.py in100.jsonl sweep 100 side=in forms=snap,klin,kc1,kflat,blklin,blkc1,blkflat
out100	python arm.py out100.jsonl sweep 100 side=out forms=snap,klin,kc1,kflat,blklin,blkc1,blkflat
in1000x	python arm.py in1000x.jsonl sweep 1000 side=in n=5120 forms=kc1,blkc1,blkflat
in1000y	python arm.py in1000y.jsonl sweep 1000 side=in n=5120 forms=klin,blklin,kflat
out1000x	python arm.py out1000x.jsonl sweep 1000 side=out n=5120 forms=kc1,blkc1,blkflat
out1000y	python arm.py out1000y.jsonl sweep 1000 side=out n=5120 forms=klin,blklin,kflat
eb	python arm.py eb.jsonl energy 1000 n=5,20,80,320 forms=blklin,blkc1,blkflat
w05b	python arm.py w05b.jsonl sweep 1000 W=0.5 forms=snap,blkc1,blkflat
