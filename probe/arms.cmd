a00	python kstat.py 1591673979 edm05 2 159 163 base,cut1e-2,cut1e-4 1 16
a01	python kstat.py 1591673979 edm05 2 194 197 base,cut1e-2,cut1e-4 1 16
a02	python kstat.py 1591673979 bim00 2 107 109 base,cut1e-2,cut1e-4 1 16
a03	python kstat.py 1591673979 bim04 2 127 130 base,cut1e-2,cut1e-4 1 16
a04	python kstat.py 1591673979 edm01 2 80 84 base,cut1e-2,cut1e-4 1 16
a05	python kstat.py 1591673979 fim02 2 132 135 base,cut1e-2,cut1e-4 1 16
a06	DENS=.01 python kpath.py 1591673979 edm05 1 base ; DENS=.1 python kpath.py 1591673979 edm05 1 base ; DENS=10 python kpath.py 1591673979 edm05 1 base
a07	DENS=.01 python kpath.py 1591673979 bim00 1 base ; DENS=.1 python kpath.py 1591673979 bim00 1 base ; DENS=10 python kpath.py 1591673979 bim00 1 base
a08	DENS=.01 python kpath.py 1591673979 edm01 1 base ; DENS=.1 python kpath.py 1591673979 edm01 1 base ; DENS=10 python kpath.py 1591673979 edm01 1 base
a09	DENS=.01 python kpath.py 1591673979 bim04 1 base ; DENS=.1 python kpath.py 1591673979 bim04 1 base ; DENS=10 python kpath.py 1591673979 bim04 1 base
