r6mv3-a101	python carry.py straight-dense-b 1 2 4 6 straight-dense-b.npz ap
r6mv3-a102	python carry.py straight-dense-c 1 2 4 6 straight-dense-c.npz ap
r6mv3-a103	python carry.py straight-dense-b 1 2 4 6 straight-dense-b-old.npz ap 0 2 0,0,0 'dict(split=False)'
r6mv3-a104	python carry.py straight-mid-b 1 2 4 6 straight-mid-b.npz ap
r6mv3-a105	python glued.py straight-dense-b 1 4 straight-dense-b-glued.npz 32
r6mv3-a106	python phase.py old0.json 1 4 20000 0 0,0.1,0.2,0.3,0.4 0 0
r6mv3-a107	python phase.py old1.json 1 4 20000 0 0.5,0.6,0.7,0.8,0.9 0 0
r6mv3-a108	python phase.py new0.json 1 4 20000 1 0,0.1,0.2,0.3,0.4 0 0
r6mv3-a109	python phase.py new1.json 1 4 20000 1 0.5,0.6,0.7,0.8,0.9 0 0
r6mv3-a110	python carry.py straight-dense-b 1 2 4 6 straight-dense-b-short.npz ap 17
