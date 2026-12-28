r6sce-sttc	timeout 9000 python carry.py straight-thin-c 1 2 0 6 straight-thin-c_h1.npz ap ; true
r6sce-bc1	timeout 5000 python carry.py ballcar-dense-a 1 2 6 6 ballcar-dense-a_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballcar-mid-a 1 2 6 6 ballcar-mid-a_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballcar-thin-b 1 2 6 6 ballcar-thin-b_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; true
r6sce-bs1	timeout 5000 python carry.py ballspin-dense-a 1 2 6 6 ballspin-dense-a_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; timeout 5000 python carry.py ballspin-dense-b 1 2 6 6 ballspin-dense-b_h1.npz ap 0 2 0,0,0 'dict(nang=72)' ; true
r6sce-f115c	timeout 9000 python carry.py fresh115338-mid-c 1 2 0 6 fresh115338-mid-c_h1.npz ap ; true
r6sce-stta	timeout 9000 python carry.py straight-thin-a 1 2 0 6 straight-thin-a_h1.npz ap ; true
r6sce-slta	timeout 9000 python carry.py slant-thin-a 1 2 0 6 slant-thin-a_h1.npz ap ; true
r6sce-sltc	timeout 9000 python carry.py slant-thin-c 1 2 0 6 slant-thin-c_h1.npz ap ; true
r6sce-f270c	timeout 9000 python carry.py fresh270025-thin-c 1 2 0 6 fresh270025-thin-c_h1.npz ap ; true
r6sce-f658c	timeout 9000 python carry.py fresh658038-thin-c 1 2 0 6 fresh658038-thin-c_h1.npz ap ; true
