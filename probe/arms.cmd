r6sce-f115b	timeout 9000 python carry.py fresh115338-mid-b 1 2 0 6 fresh115338-mid-b_h1.npz ap ; true
r6sce-tgtb	timeout 9000 python carry.py turning-thin-b 1 2 0 6 turning-thin-b_h1.npz ap ; true
r6sce-bc2	timeout 5000 python carry.py ballcar-dense-c 1 2 6 6 ballcar-dense-c_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballcar-mid-c 1 2 6 6 ballcar-mid-c_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; true
r6sce-bs2	timeout 5000 python carry.py ballspin-dense-c 1 2 6 6 ballspin-dense-c_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballspin-mid-b 1 2 6 6 ballspin-mid-b_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballspin-thin-b 1 2 6 6 ballspin-thin-b_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; true
