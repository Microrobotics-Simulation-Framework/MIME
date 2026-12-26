st-h2s	python qs.py n=8,12,16 o=0.137 wall=harm ds=2 arms=n,s,c tag=box
st-h2b	python qs.py n=24 o=0.137 wall=harm ds=2 arms=n,s,c tag=box
st-h5s	python qs.py n=8,12,16 o=0.137 wall=harm ds=5 arms=s,c tag=box
st-h5b	python qs.py n=24 o=0.137 wall=harm ds=5 arms=s,c tag=box
st-c2s	python qs.py n=8,12,16 o=0.137 wall=cut ds=2 arms=n,s,c tag=box
st-c2b	python qs.py n=24 o=0.137 wall=cut ds=2 arms=n,s,c tag=box
st-c5s	python qs.py n=8,12,16 o=0.137 wall=cut ds=5 arms=s,c tag=box
st-c5b	python qs.py n=24 o=0.137 wall=cut ds=5 arms=s,c tag=box
of-h2s	python qs.py n=8,12,16 o=0.5 wall=harm ds=2 arms=n,s,c tag=box
of-h2b	python qs.py n=24 o=0.5 wall=harm ds=2 arms=n,s,c tag=box
of-h5s	python qs.py n=8,12,16 o=0.5 wall=harm ds=5 arms=s,c tag=box
of-h5b	python qs.py n=24 o=0.5 wall=harm ds=5 arms=s,c tag=box
of-c2s	python qs.py n=8,12,16 o=0.5 wall=cut ds=2 arms=n,s,c tag=box
of-c2b	python qs.py n=24 o=0.5 wall=cut ds=2 arms=n,s,c tag=box
of-c5s	python qs.py n=8,12,16 o=0.5 wall=cut ds=5 arms=s,c tag=box
of-c5b	python qs.py n=24 o=0.5 wall=cut ds=5 arms=s,c tag=box
t26-h2s	python qs.py n=8,12,16 ang=26.565 wall=harm ds=2 arms=n,s,c tag=box
t26-h2b	python qs.py n=24 ang=26.565 wall=harm ds=2 arms=n,s,c tag=box
t26-h5s	python qs.py n=8,12,16 ang=26.565 wall=harm ds=5 arms=s,c tag=box
t26-h5b	python qs.py n=24 ang=26.565 wall=harm ds=5 arms=s,c tag=box
t26-c2s	python qs.py n=8,12,16 ang=26.565 wall=cut ds=2 arms=n,s,c tag=box
t26-c2b	python qs.py n=24 ang=26.565 wall=cut ds=2 arms=n,s,c tag=box
t26-c5s	python qs.py n=8,12,16 ang=26.565 wall=cut ds=5 arms=s,c tag=box
t26-c5b	python qs.py n=24 ang=26.565 wall=cut ds=5 arms=s,c tag=box
t45-h2s	python qs.py n=8,12,16 ang=45 wall=harm ds=2 arms=n,s,c tag=box
t45-h2b	python qs.py n=24 ang=45 wall=harm ds=2 arms=n,s,c tag=box
t45-h5s	python qs.py n=8,12,16 ang=45 wall=harm ds=5 arms=s,c tag=box
t45-h5b	python qs.py n=24 ang=45 wall=harm ds=5 arms=s,c tag=box
t45-c2s	python qs.py n=8,12,16 ang=45 wall=cut ds=2 arms=n,s,c tag=box
t45-c2b	python qs.py n=24 ang=45 wall=cut ds=2 arms=n,s,c tag=box
t45-c5s	python qs.py n=8,12,16 ang=45 wall=cut ds=5 arms=s,c tag=box
t45-c5b	python qs.py n=24 ang=45 wall=cut ds=5 arms=s,c tag=box
gen-h2s	python qs.py n=8,12,16 ang=35 axis=[1,2,3] wall=harm ds=2 arms=n,s,c tag=box
gen-h2b	python qs.py n=24 ang=35 axis=[1,2,3] wall=harm ds=2 arms=n,s,c tag=box
gen-h5s	python qs.py n=8,12,16 ang=35 axis=[1,2,3] wall=harm ds=5 arms=s,c tag=box
gen-h5b	python qs.py n=24 ang=35 axis=[1,2,3] wall=harm ds=5 arms=s,c tag=box
gen-c2s	python qs.py n=8,12,16 ang=35 axis=[1,2,3] wall=cut ds=2 arms=n,s,c tag=box
gen-c2b	python qs.py n=24 ang=35 axis=[1,2,3] wall=cut ds=2 arms=n,s,c tag=box
gen-c5s	python qs.py n=8,12,16 ang=35 axis=[1,2,3] wall=cut ds=5 arms=s,c tag=box
gen-c5b	python qs.py n=24 ang=35 axis=[1,2,3] wall=cut ds=5 arms=s,c tag=box
st-hedge	python qs.py n=8,12,16,24 o=0.137 wall=harm deg=1 ds=2 arms=n,s,c tag=edge
st-cedge	python qs.py n=8,12,16,24 o=0.137 wall=cut deg=1 ds=2 arms=n,s,c tag=edge
st-m1	python qs.py n=8,16 o=0.137 mass=1 ds=2 arms=n,s,c tag=dense
st-m100	python qs.py n=8,16 o=0.137 mass=100 ds=2 arms=n,s,c tag=dense
st-m10000	python qs.py n=8,16 o=0.137 mass=10000 ds=2 arms=n,s,c tag=dense
t45-hedge	python qs.py n=8,12,16,24 ang=45 wall=harm deg=1 ds=2 arms=n,s,c tag=edge
t45-cedge	python qs.py n=8,12,16,24 ang=45 wall=cut deg=1 ds=2 arms=n,s,c tag=edge
t45-m1	python qs.py n=8,16 ang=45 mass=1 ds=2 arms=n,s,c tag=dense
t45-m100	python qs.py n=8,16 ang=45 mass=100 ds=2 arms=n,s,c tag=dense
t45-m10000	python qs.py n=8,16 ang=45 mass=10000 ds=2 arms=n,s,c tag=dense
