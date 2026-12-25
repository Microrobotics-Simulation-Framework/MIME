one	python ws.py t0 suite=thin 'i=(1,)' forms=W 'lat=(2,)'
three	python ws.py t2 suite=thick 'i=(1,)' forms=W 'lat=(2,)'
parm	python ws.py parm suite=par 'i=(0,1,2,3)' 'lat=(0,)' 'gaps=(-1e-9,-1e-8,-1e-7,-1e-5,-1e-3)'
parfm	python ws.py parfm suite=par 'i=(5,7)' 'lat=(0,)' face=1 'gaps=(-1e-9,-1e-8,-1e-7,-1e-5,-1e-3)'
