r6sce-stda	timeout 14400 python carry.py straight-dense-a 1 2 0 6 straight-dense-a_h1.npz ap || true
r6sce-slda	timeout 14400 python carry.py slant-dense-a 1 2 0 6 slant-dense-a_h1.npz ap || true
r6sce-sldc	timeout 14400 python carry.py slant-dense-c 1 2 0 6 slant-dense-c_h1.npz ap || true
r6sce-lat0	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o0_h1.npz ap 0 2 0.17,0.43,0.71 || true
r6sce-lat1	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o1_h1.npz ap 0 2 0.5,0.5,0.5 || true
r6sce-lat2	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o2_h1.npz ap 0 2 0.83,0.29,0.11 || true
r6sce-lat3	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o3_h1.npz ap 0 2 0.31,0.77,0.59 || true
r6sce-lat4	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o4_h1.npz ap 0 2 0.07,0.13,0.91 || true
r6sce-lat5	timeout 14400 python carry.py straight-dense-b 1 2 0 6 straight-dense-b_o5_h1.npz ap 0 2 0.64,0.02,0.37 || true
r6sce-f964077b	timeout 14400 python carry.py fresh964077-dense-b 1 2 0 6 fresh964077-dense-b_h1.npz ap || true
r6sce-f964077c	timeout 14400 python carry.py fresh964077-dense-c 1 2 0 6 fresh964077-dense-c_h1.npz ap || true
r6sce-f511466b	timeout 14400 python carry.py fresh511466-dense-b 1 2 0 6 fresh511466-dense-b_h1.npz ap || true
r6sce-f511466c	timeout 14400 python carry.py fresh511466-dense-c 1 2 0 6 fresh511466-dense-c_h1.npz ap || true
r6sce-stma	python carry.py straight-mid-a 1 2 0 6 straight-mid-a_h1.npz ap
r6sce-stmc	python carry.py straight-mid-c 1 2 0 6 straight-mid-c_h1.npz ap
r6sce-slmc	python carry.py slant-mid-c 1 2 0 6 slant-mid-c_h1.npz ap
r6sce-f178067b	python carry.py fresh178067-mid-b 1 2 0 6 fresh178067-mid-b_h1.npz ap
