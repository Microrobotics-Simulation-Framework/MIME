r8cub-l1	python lin.py l1.json cube h=1,.9,.8 beta=0,25,443,2667,7090 ; python lin.py l1n.json cube h=1 n=4 beta=0,25,443,2667,7090
r8cub-l2	timeout 155m python lin.py l2.json cube h=.6666666667,.6 beta=0,25,443,2667,7090 ; timeout 60m python lin.py l2n.json cube h=.6666666667 n=4 beta=0,25,2667 ; true
r8cub-l3	timeout 155m python lin.py l3.json cube h=.5 beta=0,25,443,2667,7090 ; true
r8cub-lb	timeout 155m python lin.py lb.json round h=1,.8,.6666666667,.5 beta=0,25,443,2667,7090 ; true
