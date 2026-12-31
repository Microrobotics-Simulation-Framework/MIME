p2	env PACK=2 python fl.py smooth 4,6,8,10 .1 1 eig
p3	env PACK=3 python fl.py smooth 4,6,8,10 .1 1 eig
ib0	python -W ignore aui.py B '{"a":1280.0,"H":12.0,"Hz":12.0,"hR":0.6,"hP":0.45,"hD":[0.03,0.05,0.08,0.13,0.2,0.25,0.26],"hz0":0.045,"na":9,"nr":6,"nm":6}' 248.5772 4,5
ib1	python -W ignore aui.py B '{"a":1280.0,"H":12.0,"Hz":12.0,"hR":0.4,"hP":0.3,"hD":[0.02,0.03,0.045,0.07,0.1,0.15,0.2,0.25],"hz0":0.03}' 248.5772 4,5
ib1g01	python -W ignore aui.py B '{"a":1280.0,"H":12.0,"Hz":12.0,"hR":0.4,"hP":0.3,"hD":[0.02,0.03,0.045,0.07,0.1,0.15,0.2,0.25],"hz0":0.03,"delta":0.01,"hP0":0.08}' 373.5563 4,5
ia0	python -W ignore aui.py A '{"h":0.5,"nth":4,"nrho":2,"eps":0.1,"inertia":2000.0,"rbr":[0,0.02,0.06,0.15,0.33,0.6],"zextra":[0.03,0.1,0.25],"ng":8,"nphi":16,"nout":6,"nsr":2,"mots":[0]}' 369.306 4,5
ia1	python -W ignore aui.py A '{"h":0.3333,"nth":6,"nrho":3,"eps":0.1,"inertia":2000.0,"rbr":[0,0.01,0.03,0.07,0.15,0.3,0.45,0.6],"zextra":[0.015,0.045,0.1,0.2],"ng":6,"nphi":24,"nout":8,"nsr":3,"mots":[0]}' 369.306 4,5
