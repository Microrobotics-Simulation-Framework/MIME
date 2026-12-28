r6mv4-b101	python carry.py straight-mid-b 1 2 4 5 straight-mid-b.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2)'
r6mv4-b102	python carry.py slant-mid-b 1 2 4 5 slant-mid-b.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2)'
r6mv4-b103	python carry.py straight-mid-b 1 2 4 4 straight-mid-b-n4.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2)'
r6mv4-b104	python carry.py turning-mid-b 1 2 4 4 turning-mid-b.npz ap 0 3 0,0,0 'dict(tensor=2,gs=2)'
r6mv4-b105	python rest.py e1.json 1 3 4 'dict(tensor=2,gs=2,reach=3.,al=20000.,inward=True)' level
r6mv4-b106	python rest.py e2.json 1 3 4 'dict(tensor=2,gs=2,reach=3.,al=20000.,fine=(.25,))' level
r6mv4-b107	python rest.py e3.json 1 3 6 'dict(tensor=2,gs=2,reach=3.,al=20000.)' level
r6mv4-b108	python rest.py e4.json 1 3 3 'dict(tensor=2,gs=2,reach=3.,al=20000.,inward=True,fine=(.25,))' level
r6mv4-b109	python rest.py e5.json 1 5 4 'dict(gs=2,reach=3.,al=20000.)' level
r6mv4-b110	python where.py 4 7 'dict(tensor=2,gs=2,reach=3.,rho=20000.,al=20000.)' level 0
