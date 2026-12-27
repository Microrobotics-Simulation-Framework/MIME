r6u_h	python qs2.py n=8 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=harm ds=3 film=none arms=n,c w=3 ws=3
r6u_2	python qs2.py n=8 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=35 'axis=[1,2,3]' o=0.137 wall=cut D=2 ds=3 film=none arms=n,c w=3 ws=3
r6u_c	python qs2.py n=8,12,16 'phys=[[[3,3,0.5],[5,5,2.5]]]' ang=36.1 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=c w=3 ws=3
r6u_p	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=36.1 'axis=[1,2,3]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=c w=3 ws=3
r6u_q	python qs2.py n=8,12,16 'phys=[[[3,3,0.1],[5,5,0.6]]]' ang=31 'axis=[2,1,5]' o=0.137 wall=cut D=1000 ds=3 film=none,elim mode=4 arms=c w=3 ws=3
