r6mv4-f101	python bref.py b73.json 7 3 rod20 rod06 rod02
r6mv4-f102	python bref.py b64r.json 6 4 rod20 rod06 rod02
r6mv4-f103	python rest.py f125.json 1 3 4 'dict(tensor=2,gs=2,reach=1.25,inward=True)' level plate rod20 rod06 rod02
r6mv4-f104	python rest.py f15.json 1 3 4 'dict(tensor=2,gs=2,reach=1.5,inward=True)' level plate rod20 rod06 rod02
r6mv4-f105	python rest.py f2.json 1 3 4 'dict(tensor=2,gs=2,reach=2.,inward=True)' level plate rod06 rod02
r6mv4-f106	python rest.py f15n.json 1 3 4 'dict(tensor=2,gs=2,reach=1.5,inward=True,thin=False)' rod20 rod06 rod02
r6mv4-f107	python rest.py f15p.json 1 3 6 'dict(tensor=2,gs=2,reach=1.5,inward=True)' rod06 level plate
r6mv4-f108	python carry.py straight-dense-b 1 2 4 4 straight-dense-b-f15.npz ap 10 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)'
r6mv4-f109	python carry.py straight-dense-b 1 2 4 4 straight-dense-b-f2.npz ap 10 2 0,0,0 'dict(tensor=2,gs=2,inward=True)'
r6mv4-f110	python carry.py straight-dense-b 1 2 4 3 straight-dense-b-f15.npz ap 0 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)'
