r10at3-rc001	python -W ignore drop.py '{"gap":0.001,"Ks":[1,100,1000,10000],"lev":[[0.35,0.28,0.28]]}' out/ref.npz
r10at3-rc01	python -W ignore drop.py '{"gap":0.01,"Ks":[100,10000],"lev":[[0.35,0.28,0.28]]}' out/ref.npz
r10at3-w3m	python -W ignore soft.py '{"hm":0.4,"nr":3,"L":60,"gr":2.0,"H":0.5,"gap":0.01,"K":1000,"n":3,"lay":[],"mob":1.8}' out/r.json
r10at3-w4m	python -W ignore soft.py '{"hm":0.33,"nr":3,"L":60,"gr":2.0,"H":0.5,"gap":0.01,"K":1000,"n":4,"lay":[],"mob":1.8}' out/r.json
r10at3-v4m	python -W ignore soft.py '{"hm":0.33,"nr":3,"L":60,"gr":2.0,"H":0.5,"gap":0.001,"K":1000,"n":4,"lay":[],"mob":2.5}' out/r.json
r10at3-v4k4	python -W ignore soft.py '{"hm":0.33,"nr":3,"L":60,"gr":2.0,"H":0.5,"gap":0.001,"K":10000,"n":4,"lay":[]}' out/r.json
r10at3-w3k4	python -W ignore soft.py '{"hm":0.33,"nr":3,"L":60,"gr":2.0,"H":0.5,"gap":0.01,"K":10000,"n":3,"lay":[0.25]}' out/r.json
