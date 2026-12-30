r8cub-s1	python lin.py s1a.json round R=2.2 h=1,.8,.6666666667,.5 beta=0,25,443 n=4 nang=80 ; python lin.py s1b.json round R=2.2 h=.4 beta=0,25,443 n=4 nang=80 ; true
r8cub-s2	timeout 155m python lin.py s2.json round R=2.2 h=.3333333333 beta=0,25,443 n=4 nang=80 ; true
r8cub-s3	python lin.py s3a.json cube room=3.6,3.6,3.6 c=1.8,1.8,1.8 h=1,.8,.6666666667,.5 beta=0,25,443 n=4 ; python lin.py s3b.json cube room=3.6,3.6,3.6 c=1.8,1.8,1.8 h=.4 beta=0,25,443 n=4 ; true
r8cub-s4	timeout 155m python lin.py s4.json cube room=3.6,3.6,3.6 c=1.8,1.8,1.8 h=.36 beta=0,25,443 n=4 ; true
r8cub-s5	python lin.py s5a.json round h=.5 beta=0,25 n=4 nang=80 L=none ; python lin.py s5b.json round h=.5 beta=0,25 n=4 nang=80 reach=2 ; python lin.py s5c.json round h=.5 beta=0,25 n=4 nang=80 L=.125,.5 ; true
