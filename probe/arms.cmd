r6sce-hd0	python carry.py slant-dense-b 0.5 2 0 6 hd0.npz ap 2
r6sce-leak	python leak.py slant-mid-b 1 1 leak-slant-mid-b.json
r6sce-rest	python rest3.py 1 0 72 6 rest_h1_g0.json && python rest3.py 1 1 72 6 rest_h1_g1.json && python rest3.py 1 2 72 6 rest_h1_g2.json
r6sce-hsmb	timeout 15000 python carry.py straight-mid-b 0.5 2 0 6 straight-mid-b_h0.5.npz ap || true
