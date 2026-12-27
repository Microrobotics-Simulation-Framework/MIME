st-p3	python qs.py n=8,12,16 o=0.137 ds=3 w=3 ws=3 arms=n,c tag=box
st-p3-24	python qs.py n=24 o=0.137 ds=3 w=3 ws=3 arms=c tag=box
st-t3	python qs.py n=8,12,16 o=0.137 ds=3 w=3 ws=3 arms=n,c D1=2 D2=4 tag=box
st-t3-24	python qs.py n=24 o=0.137 ds=3 w=3 ws=3 arms=c D1=2 D2=4 tag=box
sh-t3	python qs.py n=8,12,16 o=0.5 ds=3 w=3 ws=3 arms=n,c D1=2 D2=4 tag=box
th-p2	python qs.py n=8,12,16 o=0.95 ds=3 w=2 ws=2 arms=n,c tag=box
th-t2	python qs.py n=8,12,16 o=0.95 ds=3 w=2 ws=2 arms=n,c D1=2 D2=4 tag=box
t45-p3	python qs.py n=8,12,16 ang=45 ds=3 w=3 ws=3 arms=n,c tag=box
t45-p3-24	python qs.py n=24 ang=45 ds=3 w=3 ws=3 arms=c tag=box
t45-t3	python qs.py n=8,12,16 ang=45 ds=3 w=3 ws=3 arms=n,c D1=2 D2=4 tag=box
t45-t3-24	python qs.py n=24 ang=45 ds=3 w=3 ws=3 arms=c D1=2 D2=4 tag=box
gen-t3	python qs.py n=8,12,16 ang=35 axis=[1,2,3] ds=3 w=3 ws=3 arms=n,c D1=2 D2=4 tag=box
pl137-p3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.137 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c tag=small
pl137-p3-32	python qs.py n=32 'small={"gap":0.1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=0 arms=c tag=small
pl137-p2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.137 ds=3 w=2 ws=2 film=elim mode=0 arms=s,c tag=small
pl537-p2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.537 ds=3 w=2 ws=2 film=elim mode=0 arms=s,c tag=small
two-p3	python qs.py n=8,16 'small={"gap":0.1,"two":1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c tag=two
pl137-t3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.137 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c D1=2 D2=4 tag=small
pl137-t3-32	python qs.py n=32 'small={"gap":0.1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=0 arms=c D1=2 D2=4 tag=small
pl137-t2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.137 ds=3 w=2 ws=2 film=elim mode=0 arms=s,c D1=2 D2=4 tag=small
pl537-t2	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.537 ds=3 w=2 ws=2 film=elim mode=0 arms=s,c D1=2 D2=4 tag=small
two-t3	python qs.py n=8,16 'small={"gap":0.1,"two":1}' gap=0.1 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c D1=2 D2=4 tag=two
st-u3	python qs.py n=8,12,16 o=0.137 ds=3 w=3 ws=3 arms=n,c D1=1 D2=2 tag=box
pl137-u3	python qs.py n=4,8,16 'small={"gap":0.1}' gap=0.1 o=0.137 ds=3 w=3 ws=3 film=elim mode=0 arms=s,c D1=1 D2=2 tag=small
