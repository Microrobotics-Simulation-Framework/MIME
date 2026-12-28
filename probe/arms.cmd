r6mv4-g101	python rest.py g.json 1 3 4 'dict(tensor=2,gs=2,reach=1.5,inward=True,fine=(.25,))' near rod06
r6mv4-g102	python rest.py g2.json 1 3 4 'dict(tensor=2,gs=2,reach=1.5,inward=True)' slant
r6mv4-g103	python rest.py g3.json 1 3 4 'dict(gs=2,reach=1.5,inward=True)' tilted plate2
r6mv4-g104	python carry.py straight-mid-b 1 2 4 4 straight-mid-b-form2.npz ap 0 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)'
r6mv4-g105	python carry.py slant-mid-b 1 2 4 4 slant-mid-b-form2.npz ap 0 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)'
r6mv4-g106	python carry.py slant-dense-b 1 2 4 3 slant-dense-b-form2.npz ap 14 1.5 0,0,0 'dict(tensor=2,gs=2,inward=True)'
r6mv4-g107	python carry.py ballcar-mid-b 1 2 6 6 ballcar-mid-b-form2.npz ap 16 1.5 0,0,0 'dict(gs=2,nang=72)'
