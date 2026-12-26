t26-3s	python qs.py n=8,12,16 ang=26.565 ds=3 w=3 ws=3 arms=s,c tag=box
t26-3b	python qs.py n=24 ang=26.565 ds=3 w=3 ws=3 arms=s,c tag=box
t26-32	python qs.py n=8,12,16 ang=26.565 ds=3 w=3 ws=2 arms=c tag=box
t26-23	python qs.py n=8,12,16 ang=26.565 ds=3 w=2 ws=3 arms=c tag=box
t26-c3	python qs.py n=8,12,16 ang=26.565 wall=cut ds=3 w=3 ws=3 arms=c tag=box
t45-3s	python qs.py n=8,12,16 ang=45 ds=3 w=3 ws=3 arms=s,c tag=box
t45-3b	python qs.py n=24 ang=45 ds=3 w=3 ws=3 arms=s,c tag=box
t45-32	python qs.py n=8,12,16 ang=45 ds=3 w=3 ws=2 arms=c tag=box
t45-23	python qs.py n=8,12,16 ang=45 ds=3 w=2 ws=3 arms=c tag=box
t45-c3	python qs.py n=8,12,16 ang=45 wall=cut ds=3 w=3 ws=3 arms=c tag=box
gen-3s	python qs.py n=8,12,16 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 arms=s,c tag=box
gen-3b	python qs.py n=24 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 arms=s,c tag=box
gen-32	python qs.py n=8,12,16 ang=35 axis=[1,2,3] ds=3 w=3 ws=2 arms=c tag=box
gen-23	python qs.py n=8,12,16 ang=35 axis=[1,2,3] ds=3 w=2 ws=3 arms=c tag=box
gen-c3	python qs.py n=8,12,16 ang=35 axis=[1,2,3] wall=cut ds=3 w=3 ws=3 arms=c tag=box
st-33	python qs.py n=8,12,16,24 o=0.137 ds=3 w=3 ws=3 arms=s,c tag=box
pa2	python qs.py n=4,8,16,32 'small={"gap":0.1}' gap=0.1 ds=3 w=2 ws=2 film=none,elim mode=0 arms=s,c tag=small3
pb2	python qs.py n=4,8,16,32 'small={"gap":0.01}' gap=0.01 ds=3 w=2 ws=2 film=none,elim mode=0 arms=s,c tag=small3
ptwo2	python qs.py n=4,8,16,32 'small={"gap":0.1,"two":1}' gap=0.1 ds=3 w=2 ws=2 film=none,elim mode=0 arms=s,c tag=small3
ps2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ds=3 w=2 ws=2 film=elim mode=1 arms=s,c tag=small3
pt2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ang=35 axis=[1,2,3] ds=3 w=2 ws=2 film=none,elim mode=0 arms=s,c tag=small3
po2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.71 ds=3 w=2 ws=2 film=none,elim mode=0 arms=s,c tag=small3
pl2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ds=3 w=2 ws=2 film=joint mode=2 arms=s,c tag=small3
pa3	python qs.py n=4,8,16,32 'small={"gap":0.1}' gap=0.1 ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
pb3	python qs.py n=4,8,16,32 'small={"gap":0.01}' gap=0.01 ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
ptwo3	python qs.py n=4,8,16,32 'small={"gap":0.1,"two":1}' gap=0.1 ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
ps3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=1 arms=s,c tag=small3
pt3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
po3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.71 ds=3 w=3 ws=3 film=none,elim mode=0 arms=s,c tag=small3
pl3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 ds=3 w=3 ws=3 film=joint mode=2 arms=s,c tag=small3
d100	python qs.py n=8,12,16,24 mass=100 ds=3 arms=s,c tag=dense3
dp100	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 mass=100 ds=3 film=none,elim mode=0 arms=s,c tag=dense3
dt100	python qs.py n=8,16 ang=45 mass=100 ds=3 w=3 ws=3 arms=c tag=dense3
d10000	python qs.py n=8,12,16,24 mass=10000 ds=3 arms=s,c tag=dense3
dp10000	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 mass=10000 ds=3 film=none,elim mode=0 arms=s,c tag=dense3
dt10000	python qs.py n=8,16 ang=45 mass=10000 ds=3 w=3 ws=3 arms=c tag=dense3
e3harm	python qs.py n=8,12,16,24 wall=harm deg=1 ds=3 arms=s,c tag=edge
e3cut	python qs.py n=8,12,16,24 wall=cut deg=1 ds=3 arms=s,c tag=edge
