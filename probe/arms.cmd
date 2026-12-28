r6sce-y2a	python rest.py f2a.json 1 0 4 'dict(tensor=2,gs=2,reach=1.5,inward=True)' roda rodb platea
r6sce-y2b	python rest.py f2b.json 1 0 4 'dict(tensor=2,gs=2,reach=1.5,inward=True)' plateb boxa boxb
r6sce-y2p	python rest.py f2p.json 1 0 7 'dict(tensor=2,gs=2,reach=1.5,inward=True)' roda platea
r6sce-y2m	timeout 3300 python carry.py fresh291537-mid-b 1 2 4 4 fresh291537-mid-b_h1.npz ap 0 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)' || true
r6sce-t1	python bref.py b64.json 6 4 roda rodb platea plateb boxa boxb
r6sce-t2	python bref.py b74.json 7 4 roda rodb platea
r6sce-t3	python bref.py b74.json 7 4 plateb boxa boxb
