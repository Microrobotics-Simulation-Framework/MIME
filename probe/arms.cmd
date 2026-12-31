n1	EPSL=old,0,1e-8,1e-6,1e-5,1e-4 AL=0 python -W ignore weakrest.py slide pfin .001 1 13 .001 .003
n2	EPSL=old,0,1e-8,1e-6,1e-5,1e-4 AL=0 python -W ignore weakrest.py slide pfin .001 1 13 .001 .030
n3	EPSL=old,0,1e-8,1e-6,1e-5,1e-4 AL=0 python -W ignore weakrest.py slide pfin .001 1 13 .001 .057
c1	for n in pchev pfin ptri psq@0.7853981634; do for g in .1 .01 .001; do EPSL=old,0,1e-8,1e-6,1e-5,1e-4,1e-3 python -W ignore weakrest.py at $n $g 0; done; done
c2	for n in pchev pfin; do for g in .01 .001; do EPSL=old,0,1e-8,1e-6,1e-5,1e-4 AL=0 python -W ignore weakrest.py at $n $g 1; done; done
