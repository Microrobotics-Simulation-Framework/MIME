fB1g122x	python -W ignore aud.py B '{"delta":0.0122,"sym":0,"H":60.0,"Hz":60.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.6,"hP":0.45,"hD":[0.25,0.35,0.4],"hP0":0.12}' x 4
fB1g122n	python -W ignore aud.py B '{"delta":0.0122,"sym":0,"na":9,"nr":6,"nm":6,"H":8.0,"Hz":8.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.6,"hP":0.45,"hD":[0.25,0.35,0.4],"hP0":0.12}' z 4
fB2g122x	python -W ignore aud.py B '{"delta":0.0122,"sym":0,"H":60.0,"Hz":60.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.4,"hP":0.3,"hP0":0.08}' x 4
fB1g2353x	python -W ignore aud.py B '{"delta":0.2353,"sym":0,"H":60.0,"Hz":60.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.6,"hP":0.45,"hD":[0.25,0.35,0.4]}' x 4
fB1g2353n	python -W ignore aud.py B '{"delta":0.2353,"sym":0,"na":9,"nr":6,"nm":6,"H":8.0,"Hz":8.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.6,"hP":0.45,"hD":[0.25,0.35,0.4]}' z 4
fB2g2353x	python -W ignore aud.py B '{"delta":0.2353,"sym":0,"H":60.0,"Hz":60.0,"rot":[0.192,1.385,-0.247],"cen":[-0.125,-0.205,0.0],"hR":0.4,"hP":0.3}' x 4
l10	python fl.py layer 4,6,8 .2 .1 eig
l100	python fl.py layer 4,6,8 .2 .01 eig
l1000	python fl.py layer 4,6,8 .2 .001 eig
